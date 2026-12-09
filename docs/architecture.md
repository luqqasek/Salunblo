# System architecture

Salunblo predicts where a person is likely to look in a new image. It combines
two image-based attention predictions with preferences learned from that
person's previous images and eye fixations. The personal state is saved as a
reusable `UserProfile`; prediction does not require eye tracking on the new image.

[Interactive diagram](figures/salunblo-architecture-detailed.html) ·
[Vector SVG](figures/salunblo-architecture-detailed.svg) ·
[Vector PDF](figures/salunblo-architecture-detailed.pdf)

![Salunblo functional architecture: image signals, reusable profile and personalized attention](figures/salunblo-architecture-detailed.svg)

*Read from the inputs to the attention map. Solid arrows carry image information;
dashed arrows carry saved personal state. Each block describes a component's
purpose. DeepGaze, DINOv2 and ResNet50 are shown as complete components.*

## What each component contributes

| Component | Purpose | Contribution to prediction |
|---|---|---|
| Project-trained ResNet50 | Learn a base prediction of attention from image content | A population attention map that can be adapted to a person's spatial preferences |
| DeepGaze MSDB | Provide a complementary attention prediction | A second spatial distribution, separately calibrated when a profile is supplied |
| DINOv2 | Describe local visual content | Features used to learn semantic preferences and match similar regions across images |
| Image-detail descriptors | Describe edges, color and local contrast | Additional image maps whose influence is fitted for the person |
| Reusable user profile | Capture personal viewing preferences | Spatial adjustments, semantic and detail coefficients, priors and memories |
| Personal content memory | Transfer preferences from past images to a new one | Corrections based on attention to visually similar historical regions |
| Personalized composition | Combine the image predictions and personal evidence | A normalized attention distribution at the original image size |

ResNet50 and DeepGaze supply the two attention predictions. DINOv2 supplies
descriptors for personalization; its separate semantic path is not a third
attention map to average. DeepGaze also uses DINOv2 internally, together with
CLIP visual features. Those internal details are hidden in the functional
diagram. The loaded DINOv2 weights are shared, while preprocessing differs
between the DeepGaze and personal-feature paths.

Personal content memory compares observed attention with expected attention on
similar image regions. It transfers deviations from the population expectation,
rather than simply copying fixation coordinates from an old image. A learned
personal head also turns the short history into semantic correction coefficients.
Both mechanisms contribute to the content-preference role shown in the diagram.

## Inputs and outputs

| Operation | Inputs | Output |
|---|---|---|
| Population prediction | A new image | A population attention density |
| Profile creation | At least eight distinct images and their fixation arrays, all from one person | A reusable `UserProfile` |
| Personalized prediction | A new image and its person's saved profile | A personal attention density |
| Optional selective blur | An image, its attention density and a visible-area percentage | An image combining sharp and blurred regions |

Images are accepted as paths or PIL images and converted to RGB. Calibration
fixations are nonempty arrays of `[x, y]` coordinates in original-image pixels.
The model does not use fixation duration or order. A query image must differ
from the images used to fit its profile.

`predict()` returns a nonnegative `float32` NumPy array with shape `(H, W)` and
the original image dimensions. All pixel values sum to one. This describes a
spatial distribution of attention, not a temporal sequence of eye movements.

## Three separate operations

**Shared training** prepares the ResNet attention readout, the personal head,
feature projection and calibration initializers. These artifacts are packaged
with the pretrained components and reused across users. See the
[training stages](training.md#stages).

**User calibration** extracts image information from one person's history and
fits their personal state. The shared neural networks remain frozen. This is
the expensive `create_profile()` operation, performed before predicting on new
images.

**Prediction** extracts information from a new image and combines it with an
optional saved profile. It does not update the profile or retrain the shared
networks. Saving and loading the profile avoids repeating calibration.

```python
from salunblo import Salunblo, UserProfile

model = Salunblo(device="auto")
# images and fixations are the same person's calibration history.
profile = model.create_profile(images, fixations)
profile.save("person.npz")

# Reuse the profile later with the same model-weight bundle.
profile = UserProfile.load("person.npz")
personal_attention = model.predict("new-screen.png", profile=profile)
population_attention = model.predict("new-screen.png")
```

See the [example CLI and history format](../examples/README.md#create-a-personal-profile)
for preparing actual input files.

## Which history is used for what?

All three histories are nested subsets of the same person's calibration data.
Image-content hashes are sorted and deterministically shuffled with seed 52
before the subsets are selected. “Short” and “extended” describe subset sizes;
they do not imply chronological recency.

| History | Image count | Purpose |
|---|---:|---|
| Short | `min(N, 20)` | Fit spatial, DeepGaze and detail adjustments; infer semantic preferences; build the extra correction memory and its reliability gate |
| Extended | `min(N, 80)` | Build content memory for transferring attention preferences between similar image regions |
| Full | `N` | Fit local scale weights, gain, smoothing and a personal spatial KDE prior |

For example, a 12-image history supplies all 12 images to each role. A 100-image
history supplies 20 to the short fit, 80 to extended memory and all 100 to the
local fit. These are allocations within one history, not separate requirements
to collect 20 + 80 + N images.

Regularization is selected using held-out calibration images. A two-fold
out-of-fold pass additionally estimates remaining prediction errors without
fitting on the held-out screen groups. These predictions support an extra
memory correction, limited by a reliability gate derived from agreement across
the short history. This helps control how strongly personal evidence changes
the base predictions.

The full-history fit is called `D100` in the implementation. This is an internal
name; it does not require 100 images. The public API requires at least eight
distinct images. Shorter-history experiments in the benchmark evaluator use
separate fallback behavior described in the
[history-length experiment](../benchmarks/README.md#history-length-experiment).

## What is saved in a profile?

The profile contains the fitted spatial and content adjustments, feature
memories, local-adaptation state, a fingerprint of the shared weight bundle and
calibration-image hashes. It stores neither the original images nor raw fixation
coordinates, but it does retain information derived from the person's behavior.

The fingerprint ensures that a profile is used with the exact weight bundle for
which it was created. Image hashes prevent public inference from evaluating the
profile on an identical calibration image. Recreate a profile when switching
weight bundles. See [model limitations](model.md#personalization-and-limitations)
for the scope of the predictions.

## How a new prediction is produced

### Without a profile

The ResNet branch computes only its 384-pixel reference scale, or reuses it from
an existing full-scale cache. Its normalized prediction
is averaged with the normalized DeepGaze prediction, with a weight of 0.5 for
each. The separate personal-memory and detail-correction paths are not applied.
The result follows the same `(H, W)` output contract as personalized prediction.

### With a profile

1. **Adapt base attention.** The ResNet branch uses the saved local adaptation,
   including scale weights and spatial prior. Geometry, semantic preferences and
   extended-memory corrections adapt its prediction to the person.
2. **Calibrate DeepGaze.** The second prediction is adjusted for the person's
   geometry, concentration, smoothing and spatial preferences.
3. **Mix the two distributions.** Each branch is normalized and the two
   distributions are combined 50/50 in probability space.
4. **Refine and normalize.** Detail corrections and a reliability-weighted extra
   memory correction are added in log space. The final distribution is normalized
   over every pixel of the original image.

The diagram groups these operations into **Personalize & combine**. Personal
corrections occur both before and after the 50/50 mixture; the box summarizes
their purpose without exposing the internal layers. Tensor shapes, fitted
parameter counts and exact equations are in the
[implementation reference](architecture-implementation.md).

## Using the attention map

The map can be inspected as a heatmap or consumed by another application.
`visible_mask()` selects a requested percentage of the highest-attention pixels.
`blur()` uses that mask to combine sharp image regions with a blurred background.
The percentage refers to image area, not attention probability mass. Selective
blur is postprocessing after prediction, not a learned network stage.

## Implementation map

| Responsibility | Source |
|---|---|
| Public API, validation and history selection | [`api.py`](../src/salunblo/api.py) |
| ResNet attention readout and network loading | [`_networks.py`](../src/salunblo/_networks.py) |
| DeepGaze integration | [`_deepgaze.py`](../src/salunblo/_deepgaze.py) |
| Image assets, feature projection and local fitting | [`_provider.py`](../src/salunblo/_provider.py) |
| Profile fitting, memories and final composition | [`_composition.py`](../src/salunblo/_composition.py) |
| Personal head, spatial transforms and descriptors | [`_math.py`](../src/salunblo/_math.py) |
| Profile persistence and weight-bundle association | [`profile.py`](../src/salunblo/profile.py) |
| Image input, masks and selective blur | [`imaging.py`](../src/salunblo/imaging.py) |

For figure sources, regeneration commands and vector export, see
[maintaining the architecture figures](figures/README.md). For training artifacts
and their role in this flow, see [what training produces](training.md#what-training-produces).
