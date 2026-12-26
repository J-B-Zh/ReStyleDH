# ReStyleDH & ReStyleDH+

Official PyTorch implementation of our causal style intervention frameworks for cross-cave Dunhuang mural restoration:

- **ReStyleDH (ACM MM 2026)**: *Causal Deconfounding for Cross-Cave Style-Aware Dunhuang Mural Restoration* (DOI: [10.1145/3767308.3835976](https://doi.org/10.1145/3767308.3835976)).
- **ReStyleDH+ (Journal Extension)**: *Causal Style Intervention for Cross-Cave Dunhuang Mural Restoration*.

Run the commands below from the project root. The two ReStyleDH+ architectures use different weights. For the existing `checkpoints/epoch_040_training.pth`, go directly to [legacy inference](#legacy-inference).

## Architecture

### ReStyleDH (ACM MM 2026)

```text
256×256 RGB + mask → Swin Encoder → Feature-grid CGI (DINO-v2 KL supervision)
  → Reference-based SI (frozen Inception-v3, same-cave top-1 retrieval) → Swin Decoder → RGB
```

### ReStyleDH+ (Journal Extension)

```text
RGB + mask → Swin encoder → dot-product CGI → prototype AdaIN → Swin decoder → RGB
```

The paper model uses a frozen [Jackson style predictor](https://github.com/philipjackson/style-augmentation) with 100-dimensional descriptors. The teacher and the trainable structural projection are used only for training. The legacy checkpoint uses a separate generator with FFC blocks, a frozen ADE20K encoder and its own prototype bank.

## Environment

Tested with Python 3.11, PyTorch 2.5.1, torchvision 0.20.1, and timm 1.0.30. Install CUDA-matching PyTorch and torchvision first, then run:

```bash
python -m pip install -r requirements.txt
```

Optional evaluation dependencies are listed in `evaluations/requirements.txt`.

## External Files

```text
external/
  dinov2/
  weights/
    inception_v3/inception_v3_google.pth
    dinov2/dinov2_vits14_pretrain.pth
    styleaug/checkpoint_stylepredictor.pth
    big-lama/config.yaml
    big-lama/models/best.ckpt
    ade20k-resnet50dilated-ppm_deepsup/encoder_epoch_20.pth
checkpoints/
  restyledh_mm26/
  epoch_040_training.pth
  paper/
data/
  images/<cave>/
  seen_train/<cave>/
  test/<cave>/
  masks/
```

The MM model uses Inception-v3 and DINO-v2. The paper model uses the style predictor and [Big LaMa](https://github.com/advimman/lama) for training. Legacy inference needs only the original checkpoint and matching ADE20K encoder. Supply binary masks with zero for known pixels and nonzero for holes.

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

## Legacy inference

```bash
python tools/predict_center.py --image data/example.png --mask data/mask.png --output results/example --save-g
```

The default checkpoint is `checkpoints/epoch_040_training.pth`. The loader checks the full generator state, encoder signature and prototype settings. Epoch 40 contains 36 prototypes from nine caves. This model cannot serve as a trained paper model or as evidence for the four-cave training split.

Use a fresh output directory for each run. `result.png` preserves all known pixels. `mask.png` shows the applied mask and `inference.json` records the architecture and prototype weights. With `--save-g`, `g.png` is the raw generator output and `out.png` is the composite. Use `--device cpu` to force CPU inference or `--tile-batch-size 1` to reduce legacy GPU memory usage.

## ReStyleDH+ paper training

Prepare one training directory per seen cave (9, 14, 45 and 112). Keep the held-out split in `data/test`. The reference builder excludes matching parent directory and file name pairs as well as byte-identical copies. Supply the original test files to detect renamed copies. The training and prototype image lists must match.

```bash
python tools/paper_bank.py --images data/seen_train --exclude data/test --clusters 4 --output checkpoints/paper/seen.pt
python train_paper.py --config configs/paper.json --stage both
```

For four GPUs, replace the training command with

```bash
torchrun --standalone --nproc-per-node 4 train_paper.py --config configs/paper.json --stage both
```

Stage 1 (`--stage prompt`) freezes LaMa and optimizes two prompts in each of seven Haar subbands for 50 epochs. Stage 2 (`--stage restore`) reads `prompt.pt`, freezes the prompts and LaMa, and trains the restoration network for 300 epochs. The default global batch size is 16. Each input patch is 256 × 256. The implementation uses the last FFC residual block, a 1 × 1 projection with bilinear resizing, and all nodes as CGI candidates. Reconstruction and structural losses sum absolute values per sample before batch averaging.

Style loss uses unnormalized channel Gram matrices from three spatial scales. The exported `paper_*.pth` files contain the inference model and training bank. They do not contain optimizer states. Use a new output directory for a separate training run. The older `configs/train_resume.json` belongs to the legacy training code.

## ReStyleDH+ paper inference

```bash
python tools/predict_center.py --checkpoint checkpoints/paper/paper_300.pth --image data/example.png --mask data/mask.png --output results/seen
```

For unseen caves, prepare a separate pooled bank from non-test references. Pass this bank at inference without changing the trained network.

```bash
python tools/paper_bank.py --images data/unseen --exclude data/test --pooled --clusters 20 --output checkpoints/paper/unseen.pt
python tools/predict_center.py --checkpoint checkpoints/paper/paper_300.pth --bank checkpoints/paper/unseen.pt --image data/unseen.png --mask data/mask.png --output results/unseen
```

For Thangka or Shaanxi, use the corresponding reference and test directories and set the pooled cluster count to 25 or 4, respectively.

## Tests

```bash
python -m pytest tests -q
```

The integration test uses a small randomly initialized teacher and synthetic images. It checks training, serialization and inference without requiring pretrained files.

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
