# pmr-index-corpus-gpu

Index the [pi-ml-research](https://github.com/mahdikhashan/pi-ml-research) literature corpus on an NVIDIA GPU, into a
Qdrant server. It writes the same collection as `pi-ml-research corpus index`, so the app can search it.

This repository holds code only, no paper data.

## Prepare the data

On any machine, in pi-ml-research:

```bash
cd backend/python && uv sync
uv run pi-ml-research corpus build papers.jsonl
uv run pi-ml-research corpus enrich --extractor rules
```

Copy `processed/papers.parquet` and `enriched/` from the app's `<data>/retrieval/` folder to the GPU machine, into
`data/`.

## Index

Needs x86-64 Linux (glibc 2.28 or newer), Python 3.11 or newer, and an NVIDIA driver that supports CUDA 13
(580 or newer). The CUDA libraries themselves are installed by pip.

Start a Qdrant server. No Docker or root is needed; this downloads the static binary:

```bash
curl -L https://github.com/qdrant/qdrant/releases/download/v1.20.3/qdrant-x86_64-unknown-linux-musl.tar.gz | tar xz
```

Run it in its own terminal (or a `tmux` session) and leave it running. It stores its data in `./storage`.

```bash
QDRANT__SERVICE__HOST=127.0.0.1 ./qdrant
```

Keep `QDRANT__SERVICE__HOST=127.0.0.1`: by default Qdrant listens on every interface, without authentication.

With Docker, this does the same:

```bash
docker run -d --name qdrant -p 127.0.0.1:6333:6333 -v "$PWD/storage:/qdrant/storage" qdrant/qdrant
```

Then, in another terminal:

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
```

Try a sample first:

```bash
.venv/bin/python index_gpu.py data/papers.parquet --enriched data/enriched --sample 3000
```

Then index everything (the sample is kept, not repeated):

```bash
.venv/bin/python index_gpu.py data/papers.parquet --enriched data/enriched
```

It is resumable: run the same command again after an interruption. If the GPU runs out of memory, lower
`--embed-batch`. For a secured server, set `QDRANT_API_KEY`.

## Search it from the app

Copy `state/index.json` and `state/manifest.sqlite` into the app's `<data>/retrieval/` folder, replacing any there,
and start the app with `PMR_QDRANT_URL` set to the server. The app does not send a Qdrant API key yet, so reach the
server over a private link, for example an SSH tunnel:

```bash
ssh -L 6333:localhost:6333 user@gpu-machine
```

```bash
PMR_QDRANT_URL=http://localhost:6333 uv run pi-ml-research corpus search "graph neural networks for molecules"
```

Do not expose Qdrant to the internet without authentication.

## The data

The corpus is not part of this repository and its licence does not cover it. Titles and abstracts belong to their
authors and venues: check the terms of your source before you share an index.

## Licence

Apache-2.0
