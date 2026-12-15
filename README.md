# cnn-quickstart

Tiny **CNN training loop** on synthetic blobs — no dataset download. Useful to verify that training wiring works before touching real data.

## Quick start

```bash
python -m venv .venv
.\.venv\Scripts\activate   # Windows
# source .venv/bin/activate

pip install torch
python train.py
```

Runs a few steps on **CPU** by default.

## What it shows

- Model + loss + optimizer wired together
- Mini-batch loop and loss printout
- Synthetic 2D blobs as stand-in for a real dataset

## Notes

Learning / smoke-test demo — not a research baseline.

## License

MIT
