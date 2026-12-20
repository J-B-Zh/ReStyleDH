# ReStyleDH & ReStyleDH+

敦煌壁画因果去混杂修复框架的统一源码仓库，同时支持两篇对应工作：

- **ReStyleDH（ACM MM 2026 会议版）**：*Causal Deconfounding for Cross-Cave Style-Aware Dunhuang Mural Restoration*（DOI: [10.1145/3767308.3835976](https://doi.org/10.1145/3767308.3835976)）。
- **ReStyleDH+（期刊扩展版）**：对应 `configs/model_epoch040.json` 与 `configs/train_resume.json` 模型配置。

仓库不包含权重、数据、特征库、训练日志或修复结果。

## 两个版本对照

| 项目 | ReStyleDH（ACM MM 2026） | ReStyleDH+（期刊扩展版） |
|---|---|---|
| 风格干预（SI） | 同洞窟参考图 Top-1 余弦检索（`style_mode=reference`），仅在损坏区做 AdaIN + 门控 | 洞窟风格原型库软聚合（`style_mode=cave_center_global`，每洞窟 $K=4$ 聚类中心，$\tau=0.07$），无需洞窟标签 |
| 语义图推理（CGI） | 特征网格节点（`graph_node_size=32`，`vector`），仅在可见节点检索 Top-8 | 卷积压缩节点（`conv_node`，32→4→32 共 16 节点），全节点候选、50% 邻居 + 编码/解码双端 FFC 桥 |
| 教师监督（仅训练） | 冻结 DINO-v2 语义蒸馏（空间 Softmax KL，`lambda_dist=1.0`） | 冻结 LaMa FFC 特征蒸馏（`DualFFCDistillation`，`lambda_dist=0.0`），推理无需教师 |
| 风格编码器 $E_S$ | 冻结 Inception-v3（两版共用） | 冻结 Inception-v3（两版共用） |
| 配置文件 | `configs/restyledh_mm26_model.json`、`configs/restyledh_mm26_train.json` | `configs/model_epoch040.json`、`configs/train_resume.json` |
| 离线风格库工具 | `tools/build_features.py`（兼容入口 `encoder.py`） | `tools/build_features.py` → `tools/build_cave_centers.py` |
| 推理入口 | `test.py` | `tools/predict_center.py` |

## 模型结构

### ReStyleDH（ACM MM 2026）

```text
256×256 RGB + mask
  → Swin Encoder
  → 特征网格 CGI（仅可见上下文节点 Top-8 点积图聚合，DINO-v2 空间 KL 监督）
  → 同洞窟检索 SI（冻结 Inception-v3 检索同洞窟参考图，损坏区 AdaIN + 门控）
  → Swin Decoder
  → RGB prediction
```

### ReStyleDH+（期刊扩展版）

```text
1024×1024 RGB + mask
  → Swin Encoder（256×256 tiles，多尺度全图卷积融合）
  → [B,768,32,32]
  → Encoder FFC1 → Encoder FFC2
  → 卷积节点 CGI（32→16→8→4，图聚合，4→8→16→32）
  → 全图 SI（洞窟风格中心聚合、AdaIN、门控、CGI 残差）
  → Decoder FFC1 → Decoder FFC2
  → Swin Decoder（多尺度编码器跳跃连接）
  → RGB prediction g → known-region composition out
```

FFC 成对连接为 Encoder FFC2 → Decoder FFC1、Encoder FFC1 → Decoder FFC2。
四个 FFC 在 128 通道的桥接空间中运行，桥接输入、输出为学生的 768 通道深层特征。
1024 输入对应 16 个图节点；CGI 候选包含全部节点，邻居数为节点总数的 50%。

SI 用冻结 Inception-v3 编码退化输入，查询每洞窟四个聚类中心；
历史实验共有 9 个洞窟、36 个中心。温度为 0.07，每个 softmax 加权中心在求和内乘
`1/36`。中心、参数和风格编码器签名均从训练 checkpoint 读取。

该实验的训练目标为对抗损失、Gram 风格损失和编码后／解码前 FFC 特征蒸馏。
配置中 `lambda_rec=0`、`lambda_dist=0`，不启用像素重建或 DINO 蒸馏。
LaMa 只参与训练监督或训练可视化；学生推理仍需风格编码器，但无需加载 LaMa 教师。
历史实验冻结 Swin 编码器，训练解码器和中间模块；具体配置见 `configs/`。

## 目录

| 路径 | 内容 |
|---|---|
| `model/restyle.py` | `ReStyleGenerator` 与完整前向（同时支持 ReStyleDH 与 ReStyleDH+） |
| `model/swin_encoder.py`、`model/network.py` | Swin 编码器、解码器及全图卷积 |
| `model/causal_graph.py` | 会议版 `CausalGraphInference`、两版 `StyleIntervention` |
| `model/conv_node_cgi.py` | 期刊版卷积压缩节点与图聚合 |
| `model/style_reference.py`、`model/cave_centers.py` | 冻结 Inception-v3 风格编码器、同洞窟检索与洞窟原型聚合 |
| `model/semantic_teacher.py` | 会议版 DINO-v2 语义教师与空间 KL 蒸馏 |
| `model/ffc_bridge.py`、`model/dual_ffc_kd.py` | 期刊版 FFC 桥与 LaMa 特征蒸馏 |
| `model/attention_model.py` | 损失、优化器与训练 checkpoint 控制器 |
| `dataloader/data_loader.py` | 图片、mask 与可复现数据加载 |
| `saicinpainting/` | 随源码附带的 LaMa FFC、教师加载及依赖代码 |
| `train.py`、`train_ddp.py`、`test.py` | 单进程／DDP 训练入口与会议版推理入口 |
| `tools/build_features.py`、`tools/build_cave_centers.py` | 同洞窟风格特征库与洞窟风格原型库构建 |
| `tools/predict_center.py` | 期刊版按 checkpoint 配置严格加载的单图推理 |
| `configs/restyledh_mm26_model.json`、`configs/restyledh_mm26_train.json` | 会议版 ReStyleDH（ACM MM 2026）网络与训练配置 |
| `configs/model_epoch040.json`、`configs/train_resume.json` | 期刊版网络与训练配置 |

核心网络、参数名称和 checkpoint schema 保留原实现。

## 环境

已验证的历史环境为 Python 3.11、PyTorch 2.5.1、torchvision 0.20.1、timm 1.0.30。
先按自己的 CUDA 环境安装匹配的 PyTorch / torchvision，再安装依赖：

```bash
python -m pip install -r requirements.txt
```

Visdom 是可选项：`python -m pip install visdom`。
独立评估脚本的额外依赖见 `evaluations/requirements.txt`。

## 外部文件

示例相对路径如下；也可以通过配置或命令行传入任何外部绝对路径。

```text
external/
  dinov2/                                 # 仅会议版 ReStyleDH 训练用：本地 DINO-v2 源码（含 hubconf.py）
  weights/
    inception_v3/inception_v3_google.pth  # 两版共用（或官方 torchvision 文件 inception_v3_google-0cc3c7bd.pth）
    dinov2/dinov2_vits14_pretrain.pth     # 仅会议版 ReStyleDH 训练用
    big-lama/config.yaml                  # 仅期刊版 ReStyleDH+ 训练用
    big-lama/models/best.ckpt             # 仅期刊版 ReStyleDH+ 训练用，学生推理不用
checkpoints/
  restyledh_mm26/...                      # 会议版 checkpoint（使用者另行提供或训练）
  restyledh_plus/
    epoch_040_training.pth                # 期刊版 checkpoint（使用者另行提供）
data/images/<cave>/...                    # 训练图片（按洞窟分子目录）
data/masks/...                            # 训练 mask
```

`epoch_*_training.pth` 是训练 bundle，包含 G/D、优化器等状态；推理工具只加载所需部分。
期刊版 checkpoint 中嵌入的风格中心无需另建，但仍须提供签名匹配的 Inception-v3 风格编码器权重。

## Mask 与图片处理

对目标图片尺寸 `(H,W)`，外部 mask 统一执行：

```text
RGB → NEAREST(H//2,W//2) → NEAREST(H,W) → ToTensor → (mask == 0).float()
```

中间尺寸取目标图片的一半。黑色为已知区域（valid=1），非零为缺损区域（valid=0）。
学生输入为 `(RGB01*2-1)*valid`；LaMa 教师使用 `1-valid[:, :1]` 作为缺损 mask。
此流程在补边前执行。期刊版训练按配置随机裁剪 1024×1024，小图先等比例放大；会议版训练按 `configs/restyledh_mm26_train.json` 裁剪 256×256。
单图推理保留原图尺寸，反射补边到 256 的整数倍，修复后移除补边。

## 会议版 ReStyleDH（ACM MM 2026）运行方式

### 1. 构建同洞窟风格特征库

```bash
python tools/build_features.py \
  --images ./data/images \
  --output ./external/features \
  --weights_path ./external/weights \
  --exclude ./data/test
```

### 2. 训练

先确认 `configs/restyledh_mm26_train.json` 中的数据、DINO-v2 源码与权重路径：

```bash
# 仅打印命令、检查参数转换
python tools/run_feature_kd.py --config configs/restyledh_mm26_train.json --dry-run

# 单卡训练（ACM MM 2026 设置）
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 \
python tools/run_feature_kd.py --config configs/restyledh_mm26_train.json --gpu_ids 0
```

### 3. 推理评估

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

## 期刊版 ReStyleDH+ 运行方式

### 1. 构建洞窟风格原型库（新建训练时）

```bash
python tools/build_cave_centers.py \
  --features ./external/features \
  --images ./data/images \
  --weights ./external/weights \
  --output ./checkpoints/style_centers_k4.pt \
  --clusters 4
```

### 2. 单图推理

```bash
python tools/predict_center.py \
  --checkpoint ./checkpoints/restyledh_plus/epoch_040_training.pth \
  --image /path/to/image.png \
  --mask /path/to/mask.png \
  --weights ./external/weights \
  --output ./results/example \
  --device cuda:0 --save-g
```

输出目录必须尚不存在。`result.png` / `out.png` 保留输入已知区域，`g.png` 为完整网络预测。
另外保存实际使用的 `mask.png` 和 `inference.json`。

### 3. 训练与续训

先编辑 `configs/train_resume.json` 中的数据、mask、教师、风格编码器、风格中心、
mask 白名单和 `resume_from` 路径。此配置恢复外部已有的完整训练 checkpoint，
不代表从随机初始化开始复现历史 epoch40；恢复器会严格核对训练配置和数据指纹。

```bash
# 只打印命令、检查参数转换
python tools/run_feature_kd.py --config configs/train_resume.json --dry-run

# 单卡
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 \
python tools/run_feature_kd.py --config configs/train_resume.json --gpu_ids 0

# 双卡，每个进程一张卡
CUDA_VISIBLE_DEVICES=0,1 OMP_NUM_THREADS=4 \
python tools/run_feature_kd.py --config configs/train_resume.json --nproc-per-node 2
```

历史 checkpoint 的数据指纹和参数检查不会因文件复制而被绕过。
如果新建训练，须显式选择初始化、冻结策略和数据划分；迁移／初始化工具保存在 `tools/`。
风格库与训练／测试洞窟的划分应由使用者明确指定，本仓库不附带数据划分或指标承诺。

## 引用

如果本仓库对你的研究有帮助，请引用我们的会议工作：

```bibtex
@inproceedings{zhang2026restyledh,
  title     = {Causal Deconfounding for Cross-Cave Style-Aware Dunhuang Mural Restoration},
  author    = {Zhang, Jibao and Liang, Dong and Zhan, Kun},
  booktitle = {Proceedings of the 34th ACM International Conference on Multimedia (MM '26)},
  year      = {2026},
  doi       = {10.1145/3767308.3835976}
}
```

上游来源与现有许可证说明见 [THIRD_PARTY.md](THIRD_PARTY.md)。
