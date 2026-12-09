---
library_name: salunblo
pipeline_tag: image-to-image
license: other
license_name: polyform-noncommercial-1.0.0
license_link: LICENSE
tags:
- saliency
- eye-tracking
- personalized-attention
- computer-vision
- pytorch
- resnet
- dinov2
---

# Salunblo

**Personalized visual attention, from a person's viewing history.**

Salunblo predicts where a person is likely to look in a new image. Calibrate a
reusable profile from their previous images and eye fixations, then use it to
predict attention on unseen screens. Without a profile, Salunblo returns a
population attention map. Both modes use the same Python API.

**Author:** Łukasz Pszenny.

[Code](https://github.com/luqqasek/Salunblo) ·
[Quick start](#quick-start) · [Architecture](#architecture) ·
[Evaluation](#evaluation) · [Limitations](#intended-use-and-limitations) ·
[License](#license-and-attribution)

![One webpage, two people: personalized attention predictions and held-out eye fixations](https://huggingface.co/luqqasek/Salunblo/resolve/main/assets/personalization.png)

*The same webpage, two user profiles. Blue dots mark held-out eye fixations.
This is a selected illustration; see [example provenance](#example-provenance).*

## Model at a glance

| Property | Specification |
|---|---|
| Task | Population and personalized visual saliency prediction |
| Input | An image, plus an optional saved user profile |
| Output | A nonnegative `float32` NumPy attention map, original `(height, width)`, sum = 1 |
| Personalization | At least **8 distinct images** with measured fixations from one person |
| Image models | Project-trained ResNet50, DeepGaze MSDB, DINOv2 and CLIP visual features |
| Personal state | Spatial preferences, content memory and image-detail corrections |
| Checkpoint | **retrain-s7**, `composition156` bundle format |
| Runtime | Salunblo Python package; CPU, NVIDIA CUDA and Apple MPS |
| License | PolyForm Noncommercial 1.0.0 for project-owned components; upstream terms apply separately |

The output describes a **spatial distribution of attention**. It does not predict
the order or duration of eye movements. Prediction on a new image requires no
new fixation measurements once the profile has been created.

## Quick start

### Install Salunblo

Use Python **3.9–3.13** with a matching PyTorch/torchvision pair for your hardware.
[PyTorch installation guide](https://pytorch.org/get-started/locally/).

```sh
git clone --branch v0.1.1 --depth 1 https://github.com/luqqasek/Salunblo.git
cd Salunblo
python -m pip install .
python examples/predict.py --device auto
```

The example writes the attention array, heatmap, mask and blurred image to
`output/prediction/`. Applications can also install the
[release wheel](https://github.com/luqqasek/Salunblo/releases/download/v0.1.1/salunblo-0.1.1-py3-none-any.whl).

### Predict population attention

```python
import numpy as np
from salunblo import Salunblo

model = Salunblo(device="auto")  # CUDA, then MPS, then CPU
attention = model.predict("screen.png")
np.save("attention.npy", attention)

print(attention.shape)  # Original image (height, width)
print(attention.sum())  # Approximately 1.0
```

The first prediction downloads about **1.81 GB** across project and upstream
components. Later runs reuse the cache. To run offline after the first successful
download, initialize `Salunblo(local_files_only=True)`.

### Create and reuse a personal profile

Prepare `history.json` with at least eight entries in this format:

```json
[
  {"image": "calibration/screen-01.png", "fixations": [[123, 45], [210, 80]]},
  {"image": "calibration/screen-02.png", "fixations": [[90, 120], [110, 140]]}
]
```

The two entries illustrate the schema: supply at least six more **distinct**
images and their measured fixations. All records must come from the same person.
Coordinates are `[x, y]` in original-image pixels; each image needs at least one
fixation. Image paths in this example are relative to the JSON file.

```python
import json
from pathlib import Path
from salunblo import Salunblo, UserProfile

history_path = Path("history.json")
records = json.loads(history_path.read_text(encoding="utf-8"))
images = [history_path.parent / row["image"] for row in records]
fixations = [row["fixations"] for row in records]

model = Salunblo(device="auto")
profile = model.create_profile(images, fixations)
profile.save("person.npz")

# Reuse later with the same model weights.
profile = UserProfile.load("person.npz")
attention = model.predict("new-screen.png", profile=profile)
```

Calibration fits personal state while keeping the shared networks frozen. It is
more expensive than prediction, especially on CPU; save the profile for reuse.
Use a query image that is separate from the calibration screens. Profiles are
tied to the exact weight bundle and must be recreated when that bundle changes.

### Turn attention into selective blur

```python
from salunblo import blur

blur("new-screen.png", attention, visible_percent=40, radius=20).save("blurred.png")
```

![Selective blur guided by the two personal attention maps](https://huggingface.co/luqqasek/Salunblo/resolve/main/assets/selective-blur.png)

*Keep the highest-attention **40% of image area** sharp. This percentage is pixel
area, not probability mass. The illustration uses the example CLI's gray,
feathered rendering; the library's `blur()` preserves background colors and uses
a hard mask. `visible_mask()` exposes that area mask for custom applications.*

## Architecture

![Salunblo system architecture: image signals, reusable profile, personal memory and attention map](https://huggingface.co/luqqasek/Salunblo/resolve/main/assets/architecture.svg)

[Open full-size SVG](https://huggingface.co/luqqasek/Salunblo/resolve/main/assets/architecture.svg) ·
[Download vector PDF](https://huggingface.co/luqqasek/Salunblo/resolve/main/assets/architecture.pdf)

| Component | Purpose |
|---|---|
| **Our ResNet50** | Learn a base attention prediction from image content; adapt its scale and spatial behavior to the person |
| **DeepGaze MSDB** | Supply a complementary attention prediction, separately calibrated for the person |
| **DINOv2** | Describe local visual content so personal preferences transfer to similar regions |
| **Image-detail cues** | Describe edges, color and contrast for fine personal corrections |
| **User profile and memory** | Retain spatial habits, semantic preferences and deviations from expected attention in past images |
| **Personalize and combine** | Adapt the branches, mix their normalized maps 50/50, apply refinements and normalize at the original image size |

DINOv2 supplies features for personalization; it is not a third attention map in
the mixture. DeepGaze also uses DINOv2 internally alongside CLIP visual features.
The diagram treats these known models as complete components and emphasizes
what each contributes to the system.

**Without a profile**, the result is the equal mixture of the ResNet and DeepGaze
population predictions. **With a profile**, personal corrections act both before
and after that mixture. Selective blur is optional postprocessing of the final map.

### One history, three roles

Calibration uses nested subsets of the same person's `N` images:

| History | Images used | Role |
|---|---:|---|
| Short | `min(N, 20)` | Spatial, semantic and detail adjustments; extra correction memory and its reliability gate |
| Extended | `min(N, 80)` | Content memory that matches similar regions across images |
| Full | `N` | Local scale, gain and smoothing adjustments, plus a personal spatial prior |

These are subset sizes, not chronological windows or three separate data
requirements. For 12 images, all three roles use those 12 images. For 100 images,
the allocations are 20, 80 and 100. Selection uses deterministically shuffled
image-content hashes. The shared neural networks remain frozen throughout.

## Evaluation

The **retrain-s7** bundle was evaluated on five local test cohorts. Higher is
better for all three metrics below: AUC measures fixation ranking, NSS measures
standardized saliency at fixations, and CC measures density-map correlation.

| Dataset | Query observations | AUC ↑ | NSS ↑ | CC ↑ |
|---|---:|---:|---:|---:|
| UEyes | 742 | 0.815 | 1.384 | 0.377 |
| Mobile UI | 938 | 0.778 | 1.159 | 0.383 |
| WebSaliency¹ | 58 | 0.858 | 1.756 | 0.786 |
| FiWi² | 1,526 | 0.867 | 1.976 | 0.441 |
| AdSERP² | 280 | 0.957 | 3.264 | 0.365 |

¹ WebSaliency pools fixations per screen and uses a dataset profile.
² FiWi and AdSERP use external query partitions with
supervised personal calibration; these are not zero-shot results.

**Reading these results.** Query screens are held out, but people can be shared
across training and test splits. In the seven-model comparison, Salunblo receives
personal histories and external baselines do not. This compares systems with
different inputs; it is not an equal-input architecture ablation or an official
leaderboard. The table reports the retrain-s7 run. Salunblo does not lead every
dataset and metric.

AUC and NSS aggregate over fixations; CC averages person-image records using
smoothed target and prediction densities (approximately 24 px sigma). These
choices affect comparability with other reports. See the
[complete benchmark protocol and seven-model tables](https://github.com/luqqasek/Salunblo/blob/main/benchmarks/README.md#seven-model-comparison)
and [machine-readable results](https://github.com/luqqasek/Salunblo/blob/main/benchmarks/results.json).

## Training and checkpoint provenance

The bundle comes from **retrain-s7**, exported on **2026-11-19**, with training
seed 7. The project training corpus uses UI and webpage data from UEyes, Mobile
UI and WebSaliency. FiWi and AdSERP serve as external evaluations with supervised
support histories. Upstream pretrained encoders are retained.

ResNet refinement selected epoch 14. The population-only stage retained its
trained incoming checkpoint, and the personal head selected step 2500. Feature
projection, source initializers and calibration centers were fitted from the
permitted training data. The [manifest](manifest.json) records artifact hashes,
training provenance and calibration settings.

### Repository contents

| File | Role |
|---|---|
| `population.pt` | Project-trained ResNet attention readout and backbone state |
| `head.pt` | Learned personalization head |
| `pca.pt` | Fitted content-feature projection |
| `initializers.pt` | Starting state for local adaptation |
| `centers.json` | Source-specific DeepGaze calibration centers |
| `manifest.json` | Integrity hashes, calibration configuration and provenance |

No raw training images, fixation records or saved personal profiles are included
in this model repository. CLIP, DINOv2 and DeepGaze components are obtained from
their authors on first use. This includes a checksum-verified DeepGaze Python
source archive that is imported during inference.

Package v0.1.1 pins weight revision
[`d7015d34c01fad835ce109c7875f89831f99f4b9`](https://huggingface.co/luqqasek/Salunblo/tree/d7015d34c01fad835ce109c7875f89831f99f4b9).
Documentation updates on `main` do not change that pinned bundle. For an explicit
reproduction configuration:

```python
model = Salunblo(
    model_id="luqqasek/Salunblo",
    revision="d7015d34c01fad835ce109c7875f89831f99f4b9",
    device="auto",
)
```

## Intended use and limitations

Salunblo supports research on personalized attention, inspection of UI and
webpage saliency, and experiments with attention-guided image rendering.

- **Domain scope.** Development and evaluation focus on interfaces and webpages.
  Small or unrepresentative personal histories can produce poor predictions.
- **Interpretation.** A spatial density does not explain why a person looks at a
  region and does not model fixation order or duration.
- **Input alignment.** Fixations must align with the original image pixels.
  EXIF orientation is not applied automatically; keep images and coordinates in
  the same orientation. Avoid calibration/query overlap, including alternate
  crops of the same screen.
- **Profile handling.** Profiles store derived personal state, feature memories,
  calibration-image hashes and a model fingerprint. They omit original images
  and raw fixation coordinates but still contain information derived from a
  person's behavior and should be handled as user data.
- **Evaluation scope.** Query screens are held out, with people shared between
  splits. UEyes fixations are reconstructed from raw logs.
- **Runtime.** CPU, NVIDIA CUDA and Apple MPS are supported. Calibration can be
  slow on CPU. Use model instances sequentially or create separate instances
  for concurrent inference.

### Example provenance

The two illustrations use UEyes webpage `8f9844.png` and profiles `kh012` and
`kh048`, with 16 and 21 held-out fixations. The example was selected from 27
held-out webpages using profile separation and gains over swapped-profile and
population predictions. It is not an unbiased estimate of expected performance.
Heatmaps use a shared scale within the pair and a square-root display transform;
the underlying predictions are unchanged.

The webpage screenshot and eye-tracking data come from *UEyes: Understanding Visual Saliency across User Interface Types* (2023) by Yue Jiang, Luis A. Leiva, Hamed Rezazadegan Tavakoli, Paul R. B. Houssel, Julia Kylmälä and Antti Oulasvirta. The dataset is distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). [UEyes dataset and citation](https://doi.org/10.5281/zenodo.8010312).

Salunblo added predicted heatmaps, held-out fixation markers and selective blur
to the illustrations. The webpage depicts third-party interface content.

## License and attribution

Salunblo's original code and project-owned model components use
**PolyForm Noncommercial 1.0.0**. See [LICENSE](LICENSE) and
[LICENSING.md](LICENSING.md) for the grant and its scope. This is source-available
software with noncommercial restrictions. Upstream components retain their own
terms; the project license does not relicense them.

| Component | Upstream source / notice |
|---|---|
| DINOv2 | [Meta DINOv2](https://github.com/facebookresearch/dinov2); [Apache-2.0 notice](DINOv2-LICENSE) |
| CLIP | [OpenAI CLIP](https://github.com/openai/CLIP); [MIT notice](CLIP-LICENSE.txt) |
| DeepGaze MSDB | [Author repository](https://github.com/matthias-k/DeepGaze); Kümmerer, Khanuja and Bethge, *Modeling Saliency Dataset Bias*, ICCV 2025 |

DeepGaze code and weights are obtained externally from their author and remain
subject to their upstream terms. See [THIRD_PARTY.md](THIRD_PARTY.md) for provenance.

## Citation and resources

```bibtex
@software{salunblo_2026,
  author = {Pszenny, Łukasz},
  title = {Salunblo},
  version = {0.1.1},
  year = {2026},
  url = {https://github.com/luqqasek/Salunblo}
}
```

[Source and issue tracker](https://github.com/luqqasek/Salunblo) ·
[Examples](https://github.com/luqqasek/Salunblo/tree/main/examples) ·
[Training recipe](https://github.com/luqqasek/Salunblo/blob/main/docs/training.md) ·
[Data preparation](https://github.com/luqqasek/Salunblo/blob/main/datasets/README.md)

Model card for Salunblo v0.1.1 and the retrain-s7 weight bundle.
