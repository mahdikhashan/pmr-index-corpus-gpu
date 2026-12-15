# pmr-index-corpus-gpu

Index the [pi-ml-research](https://github.com/mahdikhashan/pi-ml-research) literature corpus on an NVIDIA GPU.

Needs x86-64 Linux and an NVIDIA driver 580 or newer. No root or Docker.

## Data

On your computer, copy the corpus to the GPU machine. On macOS (`PORT` is the SSH port, usually 22; `scp` takes it
as `-P`, `ssh` as `-p`):

```bash
ssh -p PORT user@gpu-machine mkdir -p pmr-index-corpus-gpu/data
cd "$HOME/Library/Application Support/pi-ml-research/retrieval"
scp -P PORT -r processed/papers.parquet enriched user@gpu-machine:pmr-index-corpus-gpu/data/
```

## Run

Setup, once:

```bash
curl -L https://github.com/qdrant/qdrant/releases/download/v1.20.3/qdrant-x86_64-unknown-linux-musl.tar.gz | tar xz
python3 -m pip install --user uv
python3 -m uv venv --clear --python 3.11 .venv    # downloads Python 3.11 if the system's is older
python3 -m uv pip install --python .venv/bin/python -r requirements.txt
```

Terminal 1, the database:

```bash
QDRANT__SERVICE__HOST=127.0.0.1 ./qdrant
```

Terminal 2, the indexer:

```bash
.venv/bin/python index_gpu.py data/papers.parquet --enriched data/enriched
```

Run it again to resume. Add `--sample 3000` for a trial.

## Use it from the app

Copy `state/index.json` and `state/manifest.sqlite` into the app's `<data>/retrieval/` folder. Then, on your computer:

```bash
ssh -p PORT -L 6333:localhost:6333 user@gpu-machine
```

```bash
PMR_QDRANT_URL=http://localhost:6333 uv run pi-ml-research corpus search "graph neural networks"
```

## Notes

- Keep Qdrant on `127.0.0.1`: it has no authentication by default.
- Paper data is not included or licensed here. Check your source's terms before sharing an index.

Apache-2.0
