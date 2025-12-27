# Classical Transformer (minimal)

This repository contains a compact, classical Transformer example implemented in PyTorch.

Files added:

- `models/transformer.py` — small Transformer wrapper using `torch.nn.Transformer` with positional encoding.
- `train.py` — minimal training loop on synthetic sequences for a quick smoke test.
- `requirements.txt` — basic dependencies: `torch`, `tqdm`.

Quick start (create a virtualenv and install dependencies):

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Run a short smoke test (CPU-friendly):

```bash
python3 train.py --epochs 1 --batch-size 16 --seq-len 16 --vocab-size 200 --device cpu
```

Next steps you might want:
- Replace the synthetic dataset in `train.py` with real tokenized text.
- Add batching, proper data loaders and tokenizers.
- Add evaluation/validation loops and checkpointing.
