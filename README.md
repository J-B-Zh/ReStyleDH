# ReStyleDH & ReStyleDH+

Official PyTorch implementation of our causal style intervention frameworks for cross-cave Dunhuang mural restoration:

- **ReStyleDH (ACM MM 2026)**: *Causal Deconfounding for Cross-Cave Style-Aware Dunhuang Mural Restoration* (DOI: [10.1145/3767308.3835976](https://doi.org/10.1145/3767308.3835976)).
- **ReStyleDH+ (Journal Extension)**: *Causal Style Intervention for Cross-Cave Dunhuang Mural Restoration*.

Pretrained weights, datasets, offline feature banks, and outputs are not included in this repository.

## Architecture

### ReStyleDH (ACM MM 2026)

```text
256×256 RGB + mask → Swin Encoder → Feature-grid CGI (DINO-v2 KL supervision)
  → Reference-based SI (frozen Inception-v3, same-cave top-1 retrieval) → Swin Decoder → RGB
```

### ReStyleDH+ (Journal Extension)

```text
1024×1024 RGB + mask → Swin Encoder → Encoder FFC1/FFC2 → Convolutional-node CGI
  → Prototype-based SI (frozen Inception-v3, K=4 prototypes/cave) → Decoder FFC1/FFC2 → Swin Decoder → RGB
```

LaMa FFC distillation is used during training only; inference requires only the generator and the frozen Inception-v3 style encoder.

## Environment

Tested with Python 3.11, PyTorch 2.5.1, torchvision 0.20.1, and timm 1.0.30. Install CUDA-matching PyTorch and torchvision first, then run:

```bash
python -m pip install -r requirements.txt
```

Optional evaluation dependencies are listed in `evaluations/requirements.txt`.

## External Files

```text
external/
  dinov2/                                 # ReStyleDH training only (local DINO-v2 repo with hubconf.py)
  weights/
    inception_v3/inception_v3_google.pth  # Shared by both versions
    dinov2/dinov2_vits14_pretrain.pth     # ReStyleDH training only
    big-lama/config.yaml                  # ReStyleDH+ training only
    big-lama/models/best.ckpt             # ReStyleDH+ training only (not required at inference)
checkpoints/
  restyledh_mm26/...                      # ReStyleDH checkpoints
  restyledh_plus/epoch_040_training.pth   # ReStyleDH+ checkpoint
data/images/<cave>/...                    # Mural images grouped by cave subdirectory
data/masks/...                            # Binary masks (0 = known, non-zero = missing)
```

## Running ReStyleDH (ACM MM 2026)

1. **Build style feature index:**

```bash
python tools/build_features.py \
  --images ./data/images \
  --output ./external/features \
  --weights_path ./external/weights \
  --exclude ./data/test
```

2. **Train** (update paths in `configs/restyledh_mm26_train.json` first):

```bash
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 \
python tools/run_feature_kd.py --config configs/restyledh_mm26_train.json --gpu_ids 0
```

3. **Evaluate:**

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

## Running ReStyleDH+

1. **Build cave style prototype bank** (for new training):

```bash
python tools/build_cave_centers.py \
  --features ./external/features \
  --images ./data/images \
  --weights ./external/weights \
  --output ./checkpoints/restyledh_plus/style_centers_k4.pt \
  --clusters 4
```

2. **Single-image inference** (output directory must not already exist):

```bash
python tools/predict_center.py \
  --checkpoint ./checkpoints/restyledh_plus/epoch_040_training.pth \
  --image /path/to/image.png \
  --mask /path/to/mask.png \
  --weights ./external/weights \
  --output ./results/example \
  --device cuda:0 --save-g
```

3. **Train / Resume** (update paths in `configs/train_resume.json` first):

```bash
# Single-GPU
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 \
python tools/run_feature_kd.py --config configs/train_resume.json --gpu_ids 0

# Multi-GPU DDP
CUDA_VISIBLE_DEVICES=0,1 OMP_NUM_THREADS=4 \
python tools/run_feature_kd.py --config configs/train_resume.json --nproc-per-node 2
```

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
