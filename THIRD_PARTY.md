# Third-party code and release provenance

- DINOv2: copied inference layers and vision transformer from the [DINOv2 at commit 6a62615](https://github.com/facebookresearch/dinov2/tree/6a62615). Its Apache-2.0 LICENSE is bundled
  under `salunblo/_vendor/dinov2/`. Imports were namespaced to this package.
- OpenAI CLIP: `Bottleneck`, `AttentionPool2d`, and `ModifiedResNet` extracted from
  the [OpenAI CLIP](https://github.com/openai/CLIP). MIT license is bundled as `_vendor/CLIP-LICENSE.txt`.
  The loader reads RN50x64 from OpenAI and extracts the visual trunk in memory.
- Salunblo fits the personal fixation prior using Gaussian kernel density
  estimation with leave-one-image-out bandwidth selection. The method follows
  the [DeepGaze calibration example](https://github.com/matthias-k/DeepGaze/blob/c7db17e2d1d7ea6468ffdee2cfaddf141095dcff/deepgaze_pytorch/custom_data.py#L54-L106).
  Salunblo implements bandwidth selection with scikit-learn and SciPy.
  Fixation data structures and density maps use pysaliency 0.2.22 by
  Matthias Kümmerer ([MIT licence](https://github.com/matthias-k/pysaliency/blob/master/LICENSE.md)).
- DeepGaze MSDB uses the [author archive](https://github.com/matthias-k/DeepGaze/tree/c7db17e2d1d7ea6468ffdee2cfaddf141095dcff).
  First use fetches and verifies the archive before importing its Python code.
  Salunblo supplies the frozen CLIP and DINOv2 backbones and clamps bicubic
  input dimensions to at least 32 pixels. DeepGaze code and weights are obtained
  externally from their author and are not bundled in the Salunblo distribution.
  See Kümmerer, Khanuja and Bethge, “Modeling Saliency Dataset Bias”, ICCV 2025.
- Salunblo: composition, geometry, calibration, descriptors, the ResNet
  population readout and local adaptation are project-owned components.
  Project-owned portions are offered under PolyForm Noncommercial 1.0.0.
  See LICENSE and LICENSING.md for the scope and third-party exclusions.
