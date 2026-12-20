# ReStyleDH & ReStyleDH+

Official PyTorch implementation of our causal style intervention frameworks for cross-cave Dunhuang mural restoration, supporting both versions in a single unified codebase:

- **ReStyleDH (ACM MM 2026)**: *Causal Deconfounding for Cross-Cave Style-Aware Dunhuang Mural Restoration* (DOI: [10.1145/3767308.3835976](https://doi.org/10.1145/3767308.3835976)).
- **ReStyleDH+ (Journal Extension)**: *Causal Style Intervention for Cross-Cave Dunhuang Mural Restoration*, configured via `configs/model_epoch040.json` and `configs/train_resume.json`.

Pretrained weights, datasets, offline feature banks, training logs, and restoration outputs are not bundled in this repository.

## Overview of the Two Versions

| Component | ReStyleDH (ACM MM 2026) | ReStyleDH+ (Journal Extension) |
|---|---|---|
| Style Intervention (SI) | Same-cave top-1 cosine reference retrieval (`style_mode=reference`); AdaIN + gating on damaged regions | Cave-balanced style prototype aggregation (`style_mode=cave_center_global`, $K=4$ prototypes/cave, $\tau=0.07$); cave-identity-free |
| Causal Graph Inference (CGI) | Feature-grid nodes (`graph_node_size=32`, `vector`); top-8 dot-product neighbors over intact nodes | Convolutional-node CGI (`conv_node`, 32→4→32, 16 nodes); all-node candidates, 50% neighbors + encoder/decoder FFC bridges |
| Teacher Supervision (Train Only) | Frozen DINO-v2 semantic distillation (spatial Softmax KL, `lambda_dist=1.0`) | Frozen LaMa FFC feature distillation (`DualFFCDistillation`, `lambda_dist=0.0`); teacher-free inference |
| Style Encoder ($E_S$) | Frozen Inception-v3 (shared) | Frozen Inception-v3 (shared) |
| Configuration Files | `configs/restyledh_mm26_model.json`, `configs/restyledh_mm26_train.json` | `configs/model_epoch040.json`, `configs/train_resume.json` |
| Offline Style Bank Tools | `tools/build_features.py` (alias: `encoder.py`) | `tools/build_features.py` → `tools/build_cave_centers.py` |
| Inference Entry Point | `test.py` | `tools/predict_center.py` |

## Architecture

### ReStyleDH (ACM MM 2026)

```text
256×256 RGB + mask
  → Swin Encoder
  → Feature-grid CGI (top-8 dot-product graph aggregation over intact context nodes; DINO-v2 spatial KL supervision)
  → Reference-based SI (frozen Inception-v3 same-cave reference retrieval; AdaIN + gating on damaged regions)
  → Swin Decoder
  → RGB prediction
```

### ReStyleDH+ (Journal Extension)

```text
1024×1024 RGB + mask
  → Swin Encoder (256×256 tiles with multi-scale whole-image convolutional fusion)
  → [B, 768, 32, 32]
  → Encoder FFC1 → Encoder FFC2
  → Convolutional-node CGI (32→16→8→4, graph aggregation, 4→8→16→32)
  → Whole-image SI (cave style prototype aggregation, AdaIN, gating, CGI residual skip)
  → Decoder FFC1 → Decoder FFC2
  → Swin Decoder (multi-scale encoder skip connections)
  → RGB prediction g → known-region composition out
```

- **Dual FFC Bridges**: Paired U-shaped skip links connect `Encoder FFC2 → Decoder FFC1` and `Encoder FFC1 → Decoder FFC2`. All four FFC blocks operate in a 128-channel bridge space mapped to/from the 768-channel bottleneck.
- **CGI**: A 1024×1024 input maps to 16 graph nodes; candidate context includes all nodes with a 50% neighbor ratio.
- **SI**: A frozen Inception-v3 encoder extracts style queries from degraded inputs and aggregates $K=4$ spherical $k$-means prototypes per cave ($\tau=0.07$). Prototype banks, hyperparameters, and encoder signatures are verified and loaded directly from training checkpoints.
- **Training Objectives**: ReStyleDH+ is trained with adversarial loss, multi-scale Gram style loss, and encoder/decoder FFC feature distillation (`lambda_rec=0`, `lambda_dist=0` in `configs/train_resume.json`). The LaMa teacher is used only during training and visualization; inference requires only the student generator and the frozen style encoder.

## Repository Structure

| Path | Description |
|---|---|
| `model/restyle.py` | `ReStyleGenerator` and full forward pass (supports both ReStyleDH and ReStyleDH+) |
| `model/swin_encoder.py`, `model/network.py` | Swin Transformer encoder, decoder, and whole-image convolutions |
| `model/causal_graph.py` | Feature-grid `CausalGraphInference` and `StyleIntervention` (reference & prototype modes) |
| `model/conv_node_cgi.py` | Convolutional-node CGI compression, graph aggregation, and reconstruction |
| `model/style_reference.py`, `model/cave_centers.py` | Frozen Inception-v3 style encoder, same-cave retriever, and cave prototype aggregation |
| `model/semantic_teacher.py` | Frozen DINO-v2 teacher and spatial KL semantic distillation (ReStyleDH) |
| `model/ffc_bridge.py`, `model/dual_ffc_kd.py` | FFC bridges and LaMa FFC distillation (ReStyleDH+) |
| `model/attention_model.py` | Training controller, losses, optimizers, and checkpoint management |
| `dataloader/data_loader.py` | Image/mask dataset loading and reproducible epoch sampling |
| `saicinpainting/` | Vendored LaMa FFC blocks and teacher loading utilities |
| `train.py`, `train_ddp.py`, `test.py` | Single-GPU / DDP training entry points and ReStyleDH evaluation script |
| `tools/build_features.py`, `tools/build_cave_centers.py` | Offline cave style feature index and style prototype bank builders |
| `tools/predict_center.py` | Strict single-image inference for ReStyleDH+ checkpoints |
| `tools/run_feature_kd.py` | JSON config launcher for single-GPU and DDP training |
| `configs/restyledh_mm26_model.json`, `configs/restyledh_mm26_train.json` | ReStyleDH (ACM MM 2026) architecture and training configs |
| `configs/model_epoch040.json`, `configs/train_resume.json` | ReStyleDH+ architecture and resume training configs |
| `evaluations/` | Standalone PSNR/SSIM, LPIPS, and FID evaluation scripts |

## Environment

Tested with Python 3.11, PyTorch 2.5.1, torchvision 0.20.1, and timm 1.0.30.
Install PyTorch and torchvision matching your CUDA version first, then install the remaining dependencies:

```bash
python -m pip install -r requirements.txt
```

Optional visualization support: `python -m pip install visdom`.
Additional dependencies for the standalone evaluation scripts are listed in `evaluations/requirements.txt`.

## External Files Layout

Example relative paths are shown below (any absolute paths can be passed via configs or CLI flags):

```text
external/
  dinov2/                                 # ReStyleDH training only: local DINO-v2 repo (with hubconf.py)
  weights/
    inception_v3/inception_v3_google.pth  # Shared by both versions (or torchvision inception_v3_google-0cc3c7bd.pth)
    dinov2/dinov2_vits14_pretrain.pth     # ReStyleDH training only
    big-lama/config.yaml                  # ReStyleDH+ training only
    big-lama/models/best.ckpt             # ReStyleDH+ training only (not required at inference)
checkpoints/
  restyledh_mm26/...                      # ReStyleDH checkpoints
  restyledh_plus/
    epoch_040_training.pth                # ReStyleDH+ checkpoint
data/images/<cave>/...                    # Mural images organized by cave subdirectory
data/masks/...                            # Binary degradation masks
```

`epoch_*_training.pth` stores a full training bundle (generator, discriminator, optimizers, metadata); inference scripts load only the required generator and embedded style prototypes. Matching Inception-v3 style encoder weights are still required at inference.

## Mask and Image Preprocessing

For a target image size `(H, W)`, external masks follow:

```text
RGB → NEAREST(H//2, W//2) → NEAREST(H, W) → ToTensor → (mask == 0).float()
```

Black pixels indicate known regions (`valid = 1`) and non-zero pixels indicate missing regions (`valid = 0`).
The generator receives `(RGB01 * 2 - 1) * valid`, while the LaMa teacher receives `1 - valid[:, :1]` as the hole mask.
Training crops 1024×1024 patches for ReStyleDH+ (upscaling smaller images while preserving aspect ratio) and 256×256 patches for ReStyleDH (`configs/restyledh_mm26_train.json`).
Single-image inference preserves the original resolution via reflection padding to multiples of 256 and crops the padding back out after restoration.

## Running ReStyleDH (ACM MM 2026)

### 1. Build Cave-Stratified Style Feature Index

```bash
python tools/build_features.py \
  --images ./data/images \
  --output ./external/features \
  --weights_path ./external/weights \
  --exclude ./data/test
```

### 2. Training

Update the dataset, DINO-v2 repo, and weight paths in `configs/restyledh_mm26_train.json`, then launch:

```bash
# Dry-run to inspect the generated CLI command
python tools/run_feature_kd.py --config configs/restyledh_mm26_train.json --dry-run

# Single-GPU training
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 \
python tools/run_feature_kd.py --config configs/restyledh_mm26_train.json --gpu_ids 0
```

### 3. Evaluation

```bash
python test.py \
  --name restyledh_mm26 \
  --checkpoints_dir ./checkpoints \
  --style_mode reference \
  --graph_node_size 32 \
  --graph_node_representation vector \
  --graph_context_candidates intact \
  --img_file ./data/test \
  --mask_file ./data/masks \
  --cave_file ./data/images \
  --feature_file ./external/features \
  --reference_exclude_file ./data/test \
  --weights_path ./external/weights \
  --results_dir ./results/restyledh_mm26
```

## Running ReStyleDH+ (Journal Extension)

### 1. Build Cave Style Prototype Bank (for New Training)

```bash
python tools/build_cave_centers.py \
  --features ./external/features \
  --images ./data/images \
  --weights ./external/weights \
  --output ./checkpoints/restyledh_plus/style_centers_k4.pt \
  --clusters 4
```

### 2. Single-Image Inference

```bash
python tools/predict_center.py \
  --checkpoint ./checkpoints/restyledh_plus/epoch_040_training.pth \
  --image /path/to/image.png \
  --mask /path/to/mask.png \
  --weights ./external/weights \
  --output ./results/example \
  --device cuda:0 --save-g
```

The output directory must not already exist. `result.png` / `out.png` preserve known input pixels, `g.png` saves the full raw generator output, and `mask.png` plus `inference.json` are saved alongside.

### 3. Training and Resuming

Edit the dataset, mask, teacher, style encoder, prototype bank, and `resume_from` paths in `configs/train_resume.json`. Resume strictly validates training configuration consistency and dataset fingerprints.

```bash
# Dry-run to inspect the generated CLI command
python tools/run_feature_kd.py --config configs/train_resume.json --dry-run

# Single-GPU
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 \
python tools/run_feature_kd.py --config configs/train_resume.json --gpu_ids 0

# Multi-GPU DDP (one process per GPU)
CUDA_VISIBLE_DEVICES=0,1 OMP_NUM_THREADS=4 \
python tools/run_feature_kd.py --config configs/train_resume.json --nproc-per-node 2
```

When starting a new training run from scratch, explicitly configure initialization, freeze policies, and train/test cave splits to avoid style-prototype leakage.

## Citation

If you find this repository helpful for your research, please cite:

```bibtex
@inproceedings{zhang2026restyledh,
  title     = {Causal Deconfounding for Cross-Cave Style-Aware Dunhuang Mural Restoration},
  author    = {Zhang, Jibao and Liang, Dong and Zhan, Kun},
  booktitle = {Proceedings of the 34th ACM International Conference on Multimedia (MM '26)},
  year      = {2026},
  doi       = {10.1145/3767308.3835976}
}
```

## Third-Party Notices

Upstream attributions and license notices are documented in [THIRD_PARTY.md](THIRD_PARTY.md).
