# Architecture implementation reference

Start with the [functional architecture](architecture.md) for the role of each
component and the complete calibration-to-prediction workflow. This reference
records tensor shapes, fitted parameters and the numerical composition used by
the inference implementation.

The [technical overview](figures/salunblo-architecture.html)
([SVG](figures/salunblo-architecture.svg), [PDF](figures/salunblo-architecture.pdf))
provides a supplementary view of the computation. The simplified diagram in the
architecture guide remains the main system illustration.

## Image branches


### Project-trained ResNet50

`Population` uses ResNet50 without the final classifier. Features from `layer2`,
`layer3` and `layer4` have 512, 1024 and 2048 channels. After alignment to
`48 × 48`, two coordinate maps are concatenated, giving **3586 channels**.
A `1 × 1` convolution projects them to 64 channels per scale.

The readout applies GroupNorm, GELU, a `3 × 3` convolution, GroupNorm and GELU.
It upsamples to `96 × 96`, applies a refinement block (`3 × 3` convolution,
GroupNorm, GELU), projects to one channel and upsamples to `192 × 192`.
A 384-pixel canvas is used to remove letterbox padding before resizing to the
working grid or original image dimensions.

Without a profile, only the 384-pixel reference features are computed (or reused
from an existing full-scale cache); the other scales are skipped. With a profile,
it mixes the projected 64-channel features across scales **before the remaining
readout layers**. Training defines ten scales: 128, 192, 256, 320, 384, 448, 512,
640, 768 and 1024 pixels. Runtime values come from the weight-bundle manifest.

Local adaptation, called **D100** in the code, fits scale weights, logit gain,
smoothing and the strength of a spatial KDE prior estimated from personal
fixations. It uses the full history; the name does not require 100 images.
ResNet50 and readout weights remain frozen during calibration.

### DeepGaze MSDB

DeepGaze uses **CLIP RN50x64** and **DINOv2 ViT-B/14** visual features, together
with the spatial prior `centerbias.npy`, to produce a complementary attention
density. The CLIP adapter uses its visual trunk without attention pooling.
DeepGaze and the separate semantic path share the same loaded DINOv2 model
object, but use different preprocessing and do not necessarily share feature
tensors.

DeepGaze uses `Salunblo(pixel_per_dva=35.0)` by default. This is measured in the
internally resized input (longest side at most 1024 pixels); it remains unchanged
by resizing to preserve the released model behavior. A positive finite override
applies to both calibration and inference and is saved with each profile.

A personal profile calibrates this density with nine parameters: six geometric
parameters, logit scaling, smoothing and the strength of a personal prior.
That prior is a clipped log ratio between smoothed observed fixation density and
smoothed DeepGaze expectation over the short history.

### DINOv2 semantics and feature memory

The separate semantic path letterboxes the image and resizes it to `392 × 392`.
DINOv2 produces `768 × 28 × 28` patch features. Interpolation to `24 × 24` and
a training-fitted PCA projection yield **256 × 24 × 24** features, sampled back
onto the actual image region.

The first 64 channels are standardized and joined with 25 spatial basis maps.
Over the short history, these 89 channels are weighted by the difference between
observed fixations and population prediction, then averaged. A pretrained
**89 → 64 → 89 MLP with GELU** maps this moment vector to correction coefficients.
Inference uses its first 64 outputs, bounded by `0.125 · tanh`, to compute a
semantic correction on the new image.

The extended history supplies **256-dimensional feature memory**. Each historical
grid cell has a normalized DINOv2 key and observed/expected attention masses.
Expected mass comes from an equal mixture of base ResNet and DeepGaze densities
on the 24-pixel grid. Query-to-history feature similarity determines kernel
weights. The log ratio of weighted observed to expected mass, clipped to
`[-2, 2]`, becomes a preference correction.

### Image-detail descriptors

This branch computes 16 handcrafted maps: intensity, saturation, color
differences, morphological responses, edges and local contrast. Interactions
with spatial bases `1`, `x`, `y` and `xy` produce **64 channels at 96 × 96**.
The profile fits their coefficients. Their weighted sum corrects the prediction
after the ResNet and DeepGaze distributions have been mixed.

## Numerical composition


Without a profile, Salunblo averages two normalized spatial distributions:

$$
p_0 = 0.5\,p_{\mathrm{ResNet}} + 0.5\,p_{\mathrm{DeepGaze}}.
$$

With a profile, the model computes locally adapted ResNet logits, warps their
geometry, and adds the semantic correction plus half the extended-memory
correction. It separately calibrates DeepGaze. After normalization, these two
branches are mixed 50/50. Detail and extra-memory corrections are added **in log
space**, followed by normalization over all pixels:

$$
p_u = \operatorname{softmax}_{H\times W}
\left[\log\left(0.5\,p_{\mathrm{local},u} + 0.5\,p_{\mathrm{DG},u}\right)
+ d_u + 0.5\,g_u\,k_{\mathrm{extra},u}\right].
$$

Here `d_u` already includes the factor `0.5` applied to the weighted descriptor
sum. Corrections are resized to the target map. The final spatial softmax makes
the density sum to one.

## Source locations

- [`_networks.py`](../src/salunblo/_networks.py): population feature extraction,
  readout and network loading.
- [`_provider.py`](../src/salunblo/_provider.py): semantic assets, PCA, spatial
  priors and local fitting.
- [`_composition.py`](../src/salunblo/_composition.py): profile fitting,
  feature memories, reliability gating and prediction composition.
- [`_math.py`](../src/salunblo/_math.py): transforms, calibration parameters,
  personal MLP and visual descriptors.
- [`_deepgaze.py`](../src/salunblo/_deepgaze.py): the DeepGaze adapter.

The [history protocol](architecture.md#which-history-is-used-for-what) explains
how calibration examples are allocated. The [training guide](training.md)
describes how shared weights and fitted artifacts are produced.
