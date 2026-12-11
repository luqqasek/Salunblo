# Salunblo

**Personalized visual attention prediction and selective image blur.**

Salunblo predicts where a person is likely to look in an image. Create a reusable
profile from that person's images and eye fixations, then predict attention on new
images. Without a profile, the same API returns a population prediction.

[Model weights](https://huggingface.co/luqqasek/Salunblo) · [Examples](examples/README.md) · [Architecture](docs/architecture.md) · [Benchmarks](benchmarks/README.md) · [Training](docs/training.md)

![Two people, one webpage, different attention predictions](assets/personalization.png)

*The same webpage with two user profiles. Blue dots show held-out eye fixations.
See [example details](docs/model.md#illustrated-examples) for selection and rendering.*

## Install v0.1.1

Python 3.9 through 3.13 is supported. Install a matching PyTorch/torchvision pair for your
hardware using the [PyTorch installation instructions](https://pytorch.org/get-started/locally/).
See [GPU setup](docs/development.md#gpu-checks) for the tested Python 3.12/CUDA configuration.

To install the release with its example images and scripts, run these commands
in a Python environment for Salunblo.

```sh
git clone --branch v0.1.1 --depth 1 https://github.com/luqqasek/Salunblo.git
cd Salunblo
python -m pip install .
```

For applications that only need the library, install the release wheel directly.

```sh
python -m pip install https://github.com/luqqasek/Salunblo/releases/download/v0.1.1/salunblo-0.1.1-py3-none-any.whl
```

The API supports CPU, NVIDIA CUDA and Apple MPS. Some dependencies, including
pysaliency, may require a compiler. See [development](docs/development.md)
for editable installation and tests.

## Try it

```sh
python examples/predict.py --device auto
```

This uses the included webpage image and saves `attention.npy`, `heatmap.png`,
`mask.png` and `blurred.png` to `output/prediction/`. To use your own image:

```sh
python examples/predict.py --image screen.png --output output/my-screen
```

The first prediction downloads about **1.81 GB**; later runs reuse the cache.
Project weights come from Hugging Face. CLIP, DINOv2 and DeepGaze components,
including the checksum-verified DeepGaze Python archive, come from their authors.
Use `Salunblo(local_files_only=True)` for offline inference after the first run.
See [weights and caching](docs/model.md#weights-and-caching) for local bundles
and the pinned model revision.

```python
from salunblo import Salunblo

model = Salunblo(device="auto")  # CUDA, then MPS, then CPU
heatmap = model.predict("screen.png")
```

`Salunblo(pixel_per_dva=21.75)` overrides DeepGaze's viewing-geometry assumption.
The default is 35 pixels per visual degree **after internal image resizing**, so
existing predictions are preserved. Use the same setting when creating and using
a profile; see [geometry and profile compatibility](docs/model.md#weights-and-caching).

`heatmap` is a normalized float32 NumPy array with the original image's `(height, width)`.
Values sum to one. It is a spatial attention distribution, not a scanpath or a
sequence of predicted fixations.

## Personalize

Supply at least **eight distinct calibration images** and a nonempty list of
pixel `[x, y]` fixations for each image, all from one person:

```python
from salunblo import Salunblo, UserProfile, blur

model = Salunblo(device="auto")
# images: paths or PIL images; fixations: one list of [x, y] points per image
profile = model.create_profile(images, fixations)
profile.save("person.npz")
profile = UserProfile.load("person.npz")

heatmap = model.predict("new-screen.png", profile=profile)
blur("new-screen.png", heatmap, visible_percent=40, radius=20).save("blurred.png")
```

Calibration optimizes the person's profile while keeping shared networks frozen.
It can take substantially longer than prediction, particularly on CPU. Reuse the
saved profile. It is tied to the exact weight bundle and cannot be transferred
between model versions. Target images must be different from calibration images.
Coordinates are in original-image pixels; durations are not used, and EXIF rotation
is not applied automatically. See the [JSON history format and CLI](examples/README.md).

See [measured runtime and memory](benchmarks/runtime.md) for calibration with
8/20/80 images, warm prediction latency, RAM/VRAM and saved-profile size.

## How it works

![Salunblo architecture: image signals, user profile and personalized attention](docs/figures/salunblo-architecture-detailed.svg)

A project-trained ResNet50 and DeepGaze produce complementary attention
predictions. DINOv2 describes image content so personal memory can transfer
preferences to similar regions. Image-detail cues provide further corrections.

A reusable profile captures the person's spatial habits, content preferences
and sensitivity to visual details. Calibration keeps the shared networks frozen.
Prediction adapts and combines the two attention maps, applies personal
corrections and returns a normalized map at the original image size. Without a
profile, it returns the equal mixture of the two population predictions.

See the [architecture guide](docs/architecture.md) for the roles of the short,
extended and full histories, or [open the diagram](docs/figures/salunblo-architecture-detailed.html)
to inspect the flow.

## Selective blur

![Personalized selection of 40 percent of image area](assets/selective-blur.png)

*The example CLI keeps the top 40% of image area sharp and applies gray blur
with feathered edges elsewhere. The library's `blur()` uses a hard mask and
preserves background colors.*

The percentage refers to **image area**, not probability mass. `visible_mask()`
returns the exact area mask for your own rendering or UI integration.

## Benchmarks

### Does the person's own history help?

Paired controls compare the same frozen model on the same held-out queries.
The wrong-person control uses the **same calibration screens** as the matched
own-person profile, changing whose fixations are supplied.

| Dataset | Observers | NSS gain: own vs no history [95% CI] | NSS gain: matched own vs wrong person [95% CI] |
|---|---:|---|---|
| Mobile UI | 30 | +0.392 [+0.303, +0.483] | +0.735 [+0.613, +0.859] |
| UEyes | 18 | +0.261 [+0.195, +0.328] | +0.169 [+0.103, +0.243] |

These are paired observer-bootstrap intervals, conditional on the fitted bundle,
fixed screens and donor choices. People are shared with training in these two
datasets. The [full control report](benchmarks/personalization-controls.md)
includes other metrics, observer-level gains and losses, and the historical FiWi
control's small-history fallback. A separate [unseen-observer FiWi experiment](benchmarks/unseen-observers.md)
uses full profiles with 20 identical support screens per person. It tests
supervised adaptation outside shared-weight training in a related webpage domain.
Its native-density metrics and the historical controls' smoothed metrics differ;
neither table should be numerically substituted for the comparison below.

In that full-profile FiWi experiment, own-history NSS is **2.038**, versus
**1.728** without history and **1.532** with a wrong-person profile. The paired
own-minus-wrong gain is **+0.506 [95% CI: +0.396, +0.613]**, with improvement
for all 11 evaluated observers.

### Comparison with other systems

Results for the **retrain-s7** bundle with personal calibration on five test cohorts:

| Dataset | AUC ↑ | NSS ↑ | CC ↑ |
|---|---:|---:|---:|
| UEyes | 0.815 | 1.384 | 0.377 |
| Mobile UI | 0.778 | 1.159 | 0.383 |
| WebSaliency¹ | 0.858 | 1.756 | 0.786 |
| FiWi² | 0.867 | 1.976 | 0.441 |
| AdSERP² | 0.957 | 3.264 | 0.365 |

¹ Pooled screen records with a dataset-level profile. ² External queries with supervised personal calibration.


The [seven-model comparison](benchmarks/README.md#seven-model-comparison)
includes all metrics, cohort sizes and evaluation protocols. Salunblo receives
personal histories; external baselines do not. These results compare systems
with different inputs and are not official leaderboard scores.

### Can we just adapt DeepGaze through its API?

Using the **same calibration histories, held-out queries and metric reductions**,
we fitted DeepGaze MSDB's **13 adaptation parameters plus a history-derived
spatial prior**, keeping shared networks frozen. Across 161 profiles and 3,544
observations, Salunblo scored better on **all six metrics on all five datasets**.
Adaptation improved DeepGaze's NSS everywhere, but Salunblo remained 7.3–25.9%
ahead. WebSaliency measures pooled dataset adaptation, not individual personalization.

This compares the tested systems with matched calibration data; their earlier
training exposure still differs. See the [full matched comparison](benchmarks/deepgaze-matched-comparison.md)
for scores, paired confidence intervals, settings, limitations and saved evidence.
The [reproduction guide](benchmarks/deepgaze-matched-protocol.md) covers the included
fitting/comparison script, required data and resumable execution.

### How much personal history helps

The [history-length experiment](benchmarks/README.md#history-length-experiment)
compares **0, 1, 5, 10, 20, 40 and 80 images** on fixed Mobile UI and FiWi queries.
It uses nested histories and frozen shared network weights to measure the effect
of personal calibration. The 0/1-image cases use the population model; the 5-image
case tests local adaptation only through the internal evaluator. The public API
requires at least eight images to create a profile. See the benchmark guide for
reproduction, metrics and confidence intervals.

![Effect of personal history length on Mobile UI and FiWi](benchmarks/history-length.png)

In this measured run, NSS increases from **0.758 to 1.188 (+56.7%)** on Mobile UI
(in-domain) and **1.728 to 2.055 (+18.9%)** on FiWi (outside the retraining corpus)
between 0 and 80 history images. Most of the gain is present by **20 images**;
going from 20 to 80 adds only 0.022 and 0.021 NSS, respectively. Shading shows
95% observer-bootstrap intervals, conditional on the fixed queries and one
support seed. The supplied script reports progress and ETA and resumes completed
jobs; scores, provenance and the curve are kept in `benchmarks/`.

## Train your own model

Training, data download and preparation are included and run explicitly.
The verified recipe uses native Windows, Python 3.12 and NVIDIA CUDA:

```powershell
.\tools\setup_training.ps1
.\.venv-training\Scripts\python.exe datasets/download.py --download
.\.venv-training\Scripts\python.exe datasets/prepare.py --raw datasets/raw --output datasets/prepared/v1
.\tools\train.ps1 -Devices 0 -Prepared datasets/prepared/v1 -Compute
```

See [training and resume instructions](docs/training.md) for stages, splits,
resource controls and loading the exported bundle. [Dataset preparation](datasets/README.md)
describes source downloads and coordinate conventions.

## More information

- [System architecture and interactive diagram](docs/architecture.md)
- [Model, limitations and illustration provenance](docs/model.md)
- [Tests and release builds](docs/development.md)
- [Upstream code provenance](src/salunblo/_vendor/README.md)

The source package contains no model weights, saved user profiles or training datasets.
Use each model instance sequentially; create separate instances for concurrent inference.

## License

Salunblo's original code and project-owned model components use
[PolyForm Noncommercial 1.0.0](LICENSE). This is source-available software with
noncommercial restrictions. Third-party components retain their own terms.
See [license scope](LICENSING.md) and [third-party provenance](THIRD_PARTY.md).
