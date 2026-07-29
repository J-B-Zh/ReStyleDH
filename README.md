# Causal Deconfounding for Cross-Cave Style-Aware Dunhuang Mural Restoration

[![Paper](https://img.shields.io/badge/ACM%20MM-2026-0085CA.svg)](https://doi.org/10.1145/3767308.3835976)
[![DOI](https://img.shields.io/badge/DOI-10.1145%2F3767308.3835976-blue.svg)](https://doi.org/10.1145/3767308.3835976)
[![Code](https://img.shields.io/badge/code-coming%20soon-lightgrey.svg)](#release-status)

Official repository for **"Causal Deconfounding for Cross-Cave Style-Aware
Dunhuang Mural Restoration"**, accepted by the 34th ACM International
Conference on Multimedia (**ACM MM 2026**).

**Jibao Zhang**, **Dong Liang** (corresponding author), and **Kun Zhan**

> The source code, trained models, and data preparation instructions are being
> organized and will be released in this repository.

## Overview

Dunhuang murals exhibit substantial stylistic variation across caves, periods,
pigments, and painting techniques. When murals from different caves are mixed
during training, cave style can act as a confounder: a restoration model may
learn spurious correlations between semantic content and cave-specific texture,
leading to stylistically inconsistent or semantically incorrect results.

We propose **ReStyleDH**, a causal deconfounding framework that explicitly
controls cave style during restoration. Instead of treating cross-cave variation
as an implicit domain shift, ReStyleDH formulates cave style as an observable and
intervenable variable and restores a mural under a specified target-cave style.

![Causal formulation of cross-cave mural restoration](fig/fig2.png)

## Method

ReStyleDH contains two complementary components:

- **Causal Graph Inference (CGI)** reconstructs causal semantic content by
  representing mural patches as graph nodes, retrieving semantically related
  context patches, and aggregating their information through directed edges.
- **Style Intervention (SI)** retrieves intact reference murals from the target
  cave, extracts cave-specific style representations, and injects the target
  style into the reconstructed semantic features as an explicit causal
  intervention.
- **Semantic distillation** uses frozen DINO-v2 features to guide CGI toward
  structural semantics and away from cave-specific appearance bias.

Together, CGI and SI decouple semantic reconstruction from style control,
enabling cross-cave restoration with coherent content and authentic target-cave
appearance.

## CaveDH Dataset

We construct **CaveDH**, a cave-stratified Dunhuang mural dataset designed to
make cave style explicit and intervenable.

| Property | Value |
| --- | --- |
| Number of images | 1,374 |
| Number of caves | 9 |
| Cave IDs | 9, 14, 45, 85, 112, 154, 290, 420, and 428 |
| Historical range | Northern Zhou to Late Tang Dynasty |
| Image resolution | Approximately 1,000 to 3,000 pixels |

Dataset access, preprocessing scripts, and usage terms will be announced with
the code release.

## Main Results

ReStyleDH is evaluated on nine caves under three degradation ratios. The method
achieves the best FID and LPIPS across all reported mask ratios while maintaining
competitive inference efficiency.

| Mask ratio | PSNR (higher is better) | SSIM (higher is better) | FID (lower is better) | LPIPS (lower is better) |
| --- | ---: | ---: | ---: | ---: |
| 1%-20% | **26.59** | 0.8695 | **31.26** | **0.0693** |
| 20%-40% | **25.15** | 0.7883 | **33.93** | **0.1053** |
| 40%-60% | **20.56** | **0.6134** | **75.90** | **0.2272** |

In a study with 20 domain specialists, ReStyleDH obtains a **41.3% confusion
rate** on synthetic degradations and a **25.5% best rate** on real-world degraded
murals.

## Release Status

- [x] Paper information
- [ ] Inference code
- [ ] Training code
- [ ] Pretrained checkpoints
- [ ] CaveDH data preparation and evaluation scripts
- [ ] Reproduction instructions

The repository structure, dependencies, and commands will be documented when
the implementation is released.

## Citation

If this work is useful for your research, please cite:

```bibtex
@inproceedings{zhang2026restyledh,
  author    = {Jibao Zhang and Dong Liang and Kun Zhan},
  title     = {Causal Deconfounding for Cross-Cave Style-Aware Dunhuang Mural Restoration},
  booktitle = {Proceedings of the 34th ACM International Conference on Multimedia},
  year      = {2026},
  doi       = {10.1145/3767308.3835976}
}
```

## Contact

For questions about the paper or the future code release, please contact:

- Jibao Zhang: [zhjibao2025@lzu.edu.cn](mailto:zhjibao2025@lzu.edu.cn)
- Dong Liang: [liangdong@nuaa.edu.cn](mailto:liangdong@nuaa.edu.cn)
- Kun Zhan: [kzhan@lzu.edu.cn](mailto:kzhan@lzu.edu.cn)

## License

The license for the source code and released assets will be provided together
with the implementation. Dataset access may be subject to separate cultural
heritage and source-collection terms.
