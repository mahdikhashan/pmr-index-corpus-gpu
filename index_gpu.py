#!/usr/bin/env python3
"""Index the pi-ml-research literature corpus into a Qdrant server, embedding on an NVIDIA GPU.

Writes the same collection as `pi-ml-research corpus index` (backend/python/pi_ml_research/retrieval/ in
https://github.com/mahdikhashan/pi-ml-research), so the app can search it. Input is the output of
`corpus build` (papers.parquet) and, optionally, of `corpus enrich` (the enriched/ folder).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sqlite3
import time
import uuid
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import polars as pl
from qdrant_client import QdrantClient, models

# These constants and the text layout below must match the app's retrieval/ package.
COLLECTION = "research_papers"
SCHEMA_VERSION = "1"
DENSE_FIELDS = ("abstract", "problem", "method", "experimental", "contribution")
SPARSE = "bm25"
SPARSE_MODEL = "Qdrant/bm25"
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
MAX_CHARS = 2000
NAMESPACE = uuid.UUID("6d2f5a0e-3c1b-4f5e-9a57-0b6a1c0de198")
PAYLOAD_INDEXES = {"year": models.PayloadSchemaType.INTEGER, "venue": models.PayloadSchemaType.KEYWORD,
                   "methods": models.PayloadSchemaType.KEYWORD, "datasets": models.PayloadSchemaType.KEYWORD,
                   "architectures": models.PayloadSchemaType.KEYWORD, "tasks": models.PayloadSchemaType.KEYWORD}
FACT_FIELDS = ("research_problem", "domains", "tasks", "methods", "architectures", "datasets", "metrics",
               "experimental_setup", "contributions")


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def join(*parts) -> str:
    out = ["; ".join(p) if isinstance(p, (list, tuple)) else str(p) for p in parts if p]
    return ". ".join(x for x in out if x).strip()


def representations(paper: dict, facts: dict | None) -> dict[str, str]:
    f = facts or {}
    reps = {
        "abstract": join(paper["title"], paper["abstract"]),
        "problem": join(f.get("research_problem"), f.get("tasks"), f.get("domains")),
        "method": join(f.get("methods"), f.get("architectures")),
        "experimental": join(f.get("datasets"), f.get("metrics"), f.get("experimental_setup")),
        "contribution": join(f.get("contributions")),
    }
    return {k: v for k, v in reps.items() if v}


def representation_hash(reps: dict[str, str], model: str) -> str:
    h = hashlib.sha1(model.encode())
    for k in sorted(reps):
        h.update(k.encode() + b"\0" + reps[k].encode() + b"\0")
    return h.hexdigest()[:16]


def load_facts(root: Path) -> dict[str, dict]:
    """Latest enrichment per paper; an LLM record wins over a rules record."""
    frames = []
    for extractor in ("llm", "rules"):
        files = sorted((root / extractor).glob("part-*.parquet"))
        if files:
            df = pl.concat([pl.read_parquet(f) for f in files], how="diagonal_relaxed")
            frames.append(df.sort("extracted_at").unique("paper_id", keep="last"))
    if not frames:
        return {}
    df = pl.concat(frames, how="diagonal_relaxed").unique("paper_id", keep="first", maintain_order=True)
    return {r["paper_id"]: r for r in df.iter_rows(named=True)}


class Embedder:
    def __init__(self, model: str, device: str, batch_size: int, cache: str | None):
        import onnxruntime as ort
        from fastembed import SparseTextEmbedding, TextEmbedding

        cuda = device == "cuda"
        if cuda and hasattr(ort, "preload_dlls"):
            ort.preload_dlls()  # load the CUDA libraries installed as pip packages
        self.dense = TextEmbedding(model, cache_dir=cache, cuda=cuda)
        if cuda:  # onnxruntime falls back to the CPU quietly when CUDA cannot load; do not let that pass
            used = self.dense.model.model.get_providers()
            if "CUDAExecutionProvider" not in used:
                raise SystemExit(f"CUDA did not load (providers in use: {used}). Check the driver and the "
                                 "onnxruntime-gpu version, or run with --device cpu.")
        self.sparse = SparseTextEmbedding(SPARSE_MODEL, cache_dir=cache)
        self.dim = TextEmbedding.get_embedding_size(model)
        self.batch_size = batch_size

    def passages(self, texts: list[str]) -> list[list[float]]:
        # batches are padded to their longest member, so sort by length
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        vecs = self.dense.passage_embed([texts[i][:MAX_CHARS] for i in order], batch_size=self.batch_size)
        out: list = [None] * len(texts)
        for i, v in zip(order, vecs):
            out[i] = np.asarray(v, dtype=np.float32).tolist()
        return out

    def bm25(self, texts: list[str]):
        return [models.SparseVector(indices=e.indices.tolist(), values=e.values.tolist())
                for e in self.sparse.passage_embed([t[:MAX_CHARS * 2] for t in texts])]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("papers", type=Path, help="papers.parquet from `pi-ml-research corpus build`")
    ap.add_argument("--enriched", type=Path, help="the enriched/ folder from `corpus enrich`")
    ap.add_argument("--url", default=os.environ.get("PMR_QDRANT_URL", "http://localhost:6333"), help="Qdrant server")
    ap.add_argument("--qdrant-path", type=Path, help="use an embedded store instead of a server (small samples only)")
    ap.add_argument("--state", type=Path, default=Path("state"), help="folder for index.json and manifest.sqlite")
    ap.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    ap.add_argument("--model", default=EMBED_MODEL, help="must match the app's PMR_EMBED_MODEL")
    ap.add_argument("--models-dir", help="where to cache the model files")
    ap.add_argument("--batch", type=int, default=512, help="papers per upsert (the checkpoint)")
    ap.add_argument("--embed-batch", type=int, default=256, help="texts per model batch; lower it if the GPU runs out of memory")
    ap.add_argument("--sample", type=int, default=0, help="index a random subset of N papers")
    ap.add_argument("--recreate", action="store_true", help="delete the collection first")
    args = ap.parse_args()

    papers = pl.read_parquet(args.papers)
    if args.sample and args.sample < papers.height:
        papers = papers.sample(args.sample, seed=0)
    facts = load_facts(args.enriched) if args.enriched else {}
    if args.enriched and not facts:
        raise SystemExit(f"no enrichment shards under {args.enriched}")

    embedder = Embedder(args.model, args.device, args.embed_batch, args.models_dir)
    # QDRANT_API_KEY is for a secured server
    client = (QdrantClient(path=str(args.qdrant_path)) if args.qdrant_path
              else QdrantClient(url=args.url, api_key=os.environ.get("QDRANT_API_KEY"), timeout=120))
    args.state.mkdir(parents=True, exist_ok=True)
    meta_path = args.state / "index.json"
    db = sqlite3.connect(args.state / "manifest.sqlite")
    db.execute("create table if not exists indexed (paper_id text primary key, hash text not null)")

    if args.recreate and client.collection_exists(COLLECTION):
        client.delete_collection(COLLECTION)
    if not client.collection_exists(COLLECTION):
        db.execute("delete from indexed")  # nothing is on the server, so nothing counts as done
        db.commit()
        client.create_collection(
            COLLECTION,
            vectors_config={f: models.VectorParams(size=embedder.dim, distance=models.Distance.COSINE) for f in DENSE_FIELDS},
            sparse_vectors_config={SPARSE: models.SparseVectorParams(modifier=models.Modifier.IDF)},
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # payload indexes have no effect in embedded mode
            for name, schema in PAYLOAD_INDEXES.items():
                client.create_payload_index(COLLECTION, name, schema)
        meta_path.write_text(json.dumps({"collection": COLLECTION, "embed_model": args.model, "dim": embedder.dim,
                                         "sparse_model": SPARSE_MODEL, "schema_version": SCHEMA_VERSION,
                                         "fields": list(DENSE_FIELDS), "created_at": now()}, indent=1))
    elif not meta_path.exists():
        raise SystemExit(f"the collection exists but {meta_path} does not; pass the right --state, or --recreate")
    elif json.loads(meta_path.read_text())["embed_model"] != args.model:
        raise SystemExit("the index was built with another model; use it, or --recreate")

    done = dict(db.execute("select paper_id, hash from indexed"))
    todo = []
    for p in papers.iter_rows(named=True):
        f = facts.get(p["paper_id"])
        reps = representations(p, f)
        h = representation_hash(reps, args.model)
        if done.get(p["paper_id"]) != h:
            todo.append((p, f, reps, h))
    print(f"{len(todo)} to index, {papers.height - len(todo)} already done, on {args.device}", flush=True)

    start = time.monotonic()
    for i in range(0, len(todo), args.batch):
        chunk = todo[i:i + args.batch]
        vectors: list[dict] = [{} for _ in chunk]
        for field in DENSE_FIELDS:
            idx = [j for j, (_, _, reps, _) in enumerate(chunk) if field in reps]
            if idx:
                for j, v in zip(idx, embedder.passages([chunk[j][2][field] for j in idx])):
                    vectors[j][field] = v
        for vector, sparse in zip(vectors, embedder.bm25([c[2]["abstract"] for c in chunk])):
            vector[SPARSE] = sparse
        points = []
        for (p, f, _, _), vector in zip(chunk, vectors):
            payload = {k: p[k] for k in ("paper_id", "title", "abstract", "authors", "venue", "year", "source", "content_hash")}
            payload.update(fields=sorted(k for k in vector if k != SPARSE), embed_model=args.model, indexed_at=now())
            if f:
                payload.update({k: f.get(k) for k in FACT_FIELDS})
                payload["enrichment"] = {k: f.get(k) for k in ("extractor", "model", "schema_version", "extracted_at", "confidence")}
            points.append(models.PointStruct(id=str(uuid.uuid5(NAMESPACE, p["paper_id"])), vector=vector, payload=payload))
        client.upsert(COLLECTION, points=points, wait=True)
        db.executemany("insert or replace into indexed values (?, ?)", [(c[0]["paper_id"], c[3]) for c in chunk])
        db.commit()
        n = i + len(chunk)
        rate = n / (time.monotonic() - start)
        print(f"indexed {n}/{len(todo)}  {rate:.0f} papers/s  {(len(todo) - n) / rate / 60:.0f} min left", flush=True)

    meta = json.loads(meta_path.read_text())
    total = client.count(COLLECTION, exact=True).count
    meta.update(updated_at=now(), indexed=total)
    meta_path.write_text(json.dumps(meta, indent=1))
    print(f"done: {total} papers in {COLLECTION}")
    client.close()


if __name__ == "__main__":
    main()
