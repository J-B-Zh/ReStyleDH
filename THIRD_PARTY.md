# Upstream sources and existing notices

This export preserves existing source headers and parameter names. It does not
replace the individual upstream license terms with a new project-wide license.

- The training utilities and parts of the restoration backbone originate from
  the [Pluralistic Image Completion codebase](https://github.com/lyndonzheng/Pluralistic-Inpainting) ([CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)).
- `saicinpainting/` is derived from the LaMa implementation. Its Apache 2.0
  license text is preserved in
  [third_party/licenses/LaMa-APACHE-2.0.txt](third_party/licenses/LaMa-APACHE-2.0.txt).
- The existing NVIDIA notices in `dnnlib/` are retained. These utilities are derived from [StyleGAN2-ADA-PyTorch](https://github.com/NVlabs/stylegan2-ada-pytorch) and distributed under the [NVIDIA Source Code License](third_party/licenses/NVIDIA-StyleGAN2-ADA-LICENSE.txt). That package is used
  only by the optional FID evaluation script and is not part of the restoration
  network or training forward.

No pretrained weights, datasets, feature tensors, generated figures or
upstream project images are included in this source export.

