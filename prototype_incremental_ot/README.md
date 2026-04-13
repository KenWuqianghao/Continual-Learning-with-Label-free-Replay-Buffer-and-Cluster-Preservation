# Incremental prototype learning + OT-style drift control

Phase-2 code for **incremental class addition** on CIFAR-10 (start with 2 classes, add one at a time up to 10), on top of **frozen DINOv2** features.

## Layout

- `config.py` — hyperparameters  
- `memory_manager.py` — PCA + multi-σ support selection + class memory dict  
- `losses.py` — supervised contrastive; differentiable prototype drift (MSE anchor); POT helper for **exact discrete Wasserstein monitoring** (no grad)  
- `models/head.py` — linear head on backbone features  
- `extract_embeddings.py` — cache `cifar10_*_{features,labels}.npy`  
- `train.py` — modes: `ours` | `joint` | `finetune`  
- `evaluate.py` — nearest-prototype accuracy + memory stats  

## Setup

```bash
cd prototype_incremental_ot
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Run

```bash
# 1) Frozen DINOv2 ViT-S/14 features (default)
python extract_embeddings.py --data_root ./data --out_dir ./embeddings

# 2) Train
python train.py --mode ours --log_json ./models/log_ours.json
python train.py --mode joint --log_json ./models/log_joint.json
python train.py --mode finetune --log_json ./models/log_finetune.json
```

## Method details

- **Ours**: contrastive loss on **current batch (new class only)** plus **stacked memory** (support vectors + 1 prototype embedding per old class). **Drift term**: MSE between head outputs on **old-class backbone prototypes** and a per-batch moving anchor (differentiable surrogate for prototype-preservation; see `losses.py` for POT-based Wasserstein **monitor**).  
- **Joint**: upper bound — each stage retrains on **all** seen-class data (full replay).  
- **Finetune**: lower bound — after the first stage, trains **only** on the newest class (no replay in the loss).  

Memory size stays **O(C × (num_support + 1))** stored vectors in backbone space.

## Relation to Gil’s repo

The **σ-banded PCA support** idea mirrors the multi-σ support logic in `iSL-LRCP.py`; **contrastive + prototype anchoring** is in the same family as that codebase. The incremental **2→10** schedule and **explicit drift / OT monitoring** are the new experimental pieces here.
