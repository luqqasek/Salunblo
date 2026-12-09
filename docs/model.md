# Model and data

Salunblo combines a trained ResNet50 population readout, a small learned
personalization head, DINOv2 features, and DeepGaze MSDB with CLIP visual features.
The release weights use the `composition156` bundle format and come from
the **retrain-s7** training run.

## System architecture

![Salunblo functional architecture](figures/salunblo-architecture-detailed.svg)

ResNet50 and DeepGaze supply complementary attention maps. DINOv2 supplies
content descriptors for personal preferences and memory; image details support
fine corrections. A saved user profile adapts these signals before the final
attention distribution is returned.

The [architecture guide](architecture.md) explains each component's purpose,
calibration histories, profile reuse and prediction order. It includes the
[interactive diagram](figures/salunblo-architecture-detailed.html) and vector exports.
Layer dimensions and exact equations are available in the separate
[implementation reference](architecture-implementation.md).

## Current checkpoint

The retrain-s7 export completed on 2026-11-19. ResNet refinement selected epoch 14;
the population-only stage retained epoch 0 (the trained incoming checkpoint), and
the personal head selected step 2500. PCA, source initializers and calibration
centers were fitted from this run's permitted training data. Shared weights are
frozen during user calibration.

## Weights and caching

Release v0.1.1 pins the [model revision](https://huggingface.co/luqqasek/Salunblo/tree/d7015d34c01fad835ce109c7875f89831f99f4b9).
The Hugging Face model repository supplies the manifest and five project artifacts.
On first use the loader verifies and caches author-hosted CLIP, DINOv2 and
DeepGaze components, including the DeepGaze source archive. A full local
training bundle also works with `weights_path`. See [licensing](../LICENSING.md)
and [provenance](../THIRD_PARTY.md).

Use `Salunblo(local_files_only=True)` after the first successful download to
run offline. A local bundle can be supplied with `weights_path`; its first use
also downloads the DeepGaze source archive.

Constructor options:

| Option | Purpose |
|---|---|
| `model_id` | HF repository; defaults to `luqqasek/Salunblo` or `SALUNBLO_MODEL_ID` |
| `revision` | Pin a model commit |
| `cache_dir` | Select a download cache |
| `local_files_only=True` | Use an already cached bundle offline |
| `weights_path` | Use a local bundle instead of HF |
| `device` | `auto`, `cpu`, `cuda:0`, or `mps` |
| `pixel_per_dva=35.0` | Positive, finite pixels per visual degree in DeepGaze's internally resized input |

For example, `Salunblo(device="auto", pixel_per_dva=21.75)` uses 21.75 for
both profile calibration and prediction. The default 35 preserves the released
model's behavior: it applies **after** DeepGaze's longest-side resize to at most
1024 pixels and is not automatically rescaled. It is a compatibility assumption,
not a measurement of the viewer's display. If a known original-image geometry
is 70 pixels/degree and the image is reduced by half, supply 35 for that input.
One model instance uses one fixed value; group images with compatible effective
viewing geometry together when calibrating a profile.

Profiles record this setting and prediction rejects a mismatch. Existing profiles
without the field are treated as 35. To use another value, create a model with
that value and recalibrate its profiles. The example CLIs expose the same option
as `--pixel-per-dva`. Published quality benchmarks use the default setting and
do not establish accuracy at other values.

## Personalization and limitations

Calibration uses up to 20 short-history images, up to 80 extended-history images,
and all available images for local fitting. Input hashes are deterministically
shuffled. The public API requires at least eight distinct images. Profiles store
calibrated state, not original images or raw fixation coordinates; they still
contain information derived from a person and should be handled as user data.

Predictions are spatial densities, not temporal scanpaths. No fixation durations
are modeled. The method does not establish why someone looked at an object.
Small histories and unfamiliar domains can produce poor predictions. The model
was developed using UI/web data.

The benchmark uses local held-out screens, with people shared between splits.
FiWi and AdSERP use supervised support histories. UEyes fixations are reconstructed
from raw logs. See [dataset protocols](../datasets/README.md).

The [paired control report](../benchmarks/personalization-controls.md) compares
own and population predictions, then own and wrong-person histories matched by
screen. It reports observer-bootstrap intervals and individual gains/losses.
The historical FiWi matched histories have only 1–3 screens and use fallback
adaptation. The separate [full-profile FiWi experiment](../benchmarks/unseen-observers.md)
uses 20 shared support screens and tests people outside shared-weight training.
This is external supervised adaptation, not an in-domain subject-disjoint
training result. [Runtime measurements](../benchmarks/runtime.md) describe the
public API's calibration/prediction cost on a specified machine.

## Illustrated examples

| Asset | Dataset / image | Profiles | GT counts |
|---|---|---|---|
| `assets/personalization.png`, `assets/selective-blur.png` | UEyes webpage `8f9844.png` | `kh012`, `kh048` | 16, 21 |
| `assets/mobile.png` | Original mobile agenda screen created for this release | Population prediction | — |
| `assets/example.png` | UEyes webpage `8f9844.png` | Original input only | — |

The webpage screenshot and eye-tracking data come from *UEyes: Understanding Visual Saliency across User Interface Types* (2023) by Yue Jiang, Luis A. Leiva, Hamed Rezazadegan Tavakoli, Paul R. B. Houssel, Julia Kylmälä and Antti Oulasvirta. The dataset is distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). [UEyes dataset and citation](https://doi.org/10.5281/zenodo.8010312).

`assets/example.png` shows the original webpage. Salunblo added predicted heatmaps and
held-out fixation markers to the personalization figure and applied selective blur
to the blur figure. The webpage depicts third-party interface content.

The web example was selected from 27 held-out webpages using GT separation and
own-profile gains over swapped-profile and population predictions. At 20% image
area, retention was 81.25% / 76.19% with own profiles, 37.5% / 66.67% with swapped
profiles, and 25% / 52.38% without personalization. At 40% area, own profiles retain
16/16 and 19/21 fixations before feathering. These are selected illustrations,
not unbiased estimates of expected performance or statistical significance tests.

![Original mobile agenda screen beside its population attention heatmap](../assets/mobile.png)

The mobile panel pairs a project-created agenda screen with the population heatmap
produced by the release model. This example uses no observer profile or fixation data.

Native predictions have not been altered. Heatmaps share a scale within each pair;
colors use a square-root transform and density-dependent opacity. Gray blur uses
a top-40% binary mask, Gaussian blur radius 20 px and mask feathering radius 12 px;
fixation markers are added last. The library's default `blur()` has a hard mask.
