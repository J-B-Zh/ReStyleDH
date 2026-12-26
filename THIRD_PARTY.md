# Upstream sources and existing notices

This export preserves existing source headers and parameter names. It does not
replace the individual upstream license terms with a new project-wide license.

- The training utilities and parts of the restoration backbone originate from
  the Pluralistic Image Completion codebase (CC BY-NC 4.0).
- `saicinpainting/` is derived from the LaMa implementation. Its Apache 2.0
  license text is preserved in
  [third_party/licenses/LaMa-APACHE-2.0.txt](third_party/licenses/LaMa-APACHE-2.0.txt).
- The existing NVIDIA notices in `dnnlib/` are retained. That package is used
  only by the optional FID evaluation script and is not part of the restoration
  network or training forward.

The paper style encoder uses the [Jackson style predictor](https://github.com/philipjackson/style-augmentation)
with the upstream `styleaug/checkpoints/checkpoint_stylepredictor.pth` weights.
The SHA-256 digest used for local testing is `56d907cd2683c97d105ea0418f655324e25cde868c952cc675d90c3174379f70`.
The locally supplied ADE20K encoder is used only for legacy inference.
Keep local weights, generated results and datasets separate from source distribution.

