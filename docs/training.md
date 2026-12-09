# Training Salunblo

Train the release architecture from public ImageNet ResNet50, DINOv2 ViT-B/14,
CLIP RN50x64 and DeepGaze MSDB weights. The pipeline fits Salunblo weights,
PCA and initializers from the prepared data. The release bundle is the completed
`retrain-s7` run exported on 2026-11-19.

The [architecture diagram](architecture.md) shows what each trained component
contributes at inference. Shared training creates a reusable weight bundle;
`create_profile()` later fits one person's state with those networks frozen.

## Set up and prepare data

The tested training environment is Windows, Python 3.12 and NVIDIA CUDA.
The setup script installs PyTorch 2.5.1 with CUDA 12.1. Run from the repository root:

```powershell
.\tools\setup_training.ps1
.\.venv-training\Scripts\python.exe datasets/download.py --download
.\.venv-training\Scripts\python.exe datasets/prepare.py --raw datasets/raw --output datasets/prepared/v1
```

`download.py` without `--download` lists the sources without transferring files.
See [dataset preparation](../datasets/README.md) for source URLs, existing-data
imports, coordinate conventions and interruption recovery. Downloads require
network access.

Preparation writes canonical RGB images, observations, histories and a checked
split audit. Keep that prepared directory unchanged for a run and its resumes.
Raw data and feature caches require substantially more storage than the 1.91 GB
final inference bundle. Disk and runtime needs depend on the selected releases.

## Run or resume

```powershell
# Dry run: validate inputs and print the plan.
.\tools\train.ps1 -Devices 0 -Prepared datasets/prepared/v1
# Execute training, export and evaluation.
.\tools\train.ps1 -Devices 0 -Prepared datasets/prepared/v1 -Compute
```

For two GPUs use `-Devices '0,1'`. The faster measured GPU trains coupled stages;
independent feature/profile jobs can use both GPUs. The built-in batch probe
adapts microbatches to available memory without changing effective batch size.
Workers run independently; training does not use synchronous distributed updates.

Repeat the same command and output directory to resume. Completed stages and
profiles are reused; unfinished training resumes at its saved epoch (personal
head: 250-step boundaries). For another run use
`-Seed 17 -Output training-runs/retrain-s17`. The personal head retains fixed
seed 54, so this does not vary every random seed in the pipeline.

W&B is disabled by default. `-Wandb online` or `-Wandb offline` enables logging;
credentials/entity come from your environment. Local progress and results are
always written.

The equivalent Python entry point is:

```sh
python -m pip install -e ".[training,dev]"
python -m salunblo.training.run --prepared datasets/prepared/v1 --output training-runs/retrain-s7 --devices 0 --compute
```

Omit `--compute` for a dry run. `--devices cpu` is intended for technical checks,
not a practical full-dataset training recommendation.

## Stages

| Stage | What is learned or selected |
|---|---|
| Frozen features | ImageNet ResNet50 features at 384 pixels; cached for reuse |
| Identity encoder | Training-person representation; screen-disjoint validation MRR; up to 40 epochs |
| Joint head | Population/personalized head on frozen features; up to 30 epochs |
| Resolution refinement | ResNet layer4 and head at input 384/output 192; frozen batch-norm statistics; up to 40 epochs |
| Population candidate | Image-only model, up to 10 epochs; incoming epoch 0 remains eligible |
| DINO projection | Train-only PCA: 64 channels plus 192 orthogonal residual channels |
| Personal components | Dataset initializers, 89-64-89 head and nine-parameter DeepGaze calibration centers |
| Export and evaluation | Complete inference bundle; held-out user profiles and predictions |

Checkpoint selection uses internal validation, never final test scores. The
release run selected refinement epoch 14, population epoch 0 and personal-head
step 2500. Epoch 0 here is the already trained incoming model, not random weights.
Public pretrained encoders remain part of the model.

## What training produces

| Shared artifact | Role in the architecture |
|---|---|
| `population.pt` | ResNet50 features and the learned population-attention readout |
| `head.pt` | The personal head that converts history statistics into semantic correction coefficients |
| `pca.pt` | The fitted DINOv2 projection used for personal features and content memory |
| `initializers.pt` | Dataset-level starting parameters for full-history local adaptation |
| `centers.json` | Starting centers for personal DeepGaze calibration |

CLIP, DINOv2, DeepGaze and the center-bias template are pretrained external
components resolved alongside the project artifacts. Together these form the
shared model used by the public API. The training-time identity encoder supports
representation learning; it is not a separate inference component in the
functional diagram.

A user's saved NPZ profile is produced by `create_profile()`, after shared
training. It contains fitted corrections, spatial priors and personal memories,
and is associated with the exact weight bundle. It does not update the shared
network weights. See [history roles and profile creation](architecture.md#which-history-is-used-for-what)
for the short, extended and full calibration subsets.

## Data boundaries

- UEyes preserves official test membership and all four categories. Its profile
  histories are from the same person and category.
- Mobile UI uses grouped 70/10/20 screen splits with participant coverage.
- WebSaliency preserves the supplied test membership and pools fixations per
  screen because persistent observer identities are unavailable.
- FiWi and AdSERP use explicitly separated personal support/query groups. They
  involve supervised adaptation, not zero-shot evaluation.
- Internal validation is screen/group-disjoint, with people shared between
  splits. Test target groups never enter their profile histories or shared-weight
  training. Duplicate/related screen groups are protected during preparation.

Profiles use up to 20 short-history images, 80 extended-history images and all
permitted images for local fitting. The public inference API requires at least
eight distinct images. The research evaluator records a fallback for shorter
histories; that is not the public API's default behavior.

## Evaluate and inspect outputs

```powershell
.\tools\train.ps1 -Prepared datasets/prepared/v1 -Output training-runs/retrain-s7 -Devices 0 -Stages evaluate -EvalCacheMB 2048 -EvalThreads 2 -Compute
```

Use `-Stages base`, `-Stages composition`, or `-Stages evaluate` for individual
stages once their prerequisites exist. `EvalCacheMB` bounds cached tensor payload
per evaluation worker, not total RAM. `MetricWorkers` bounds CPU metric processes.
Completed prediction/profile jobs are reused after interruption.

Evaluation resumes are bound to the prepared-data fingerprint, verified weights,
Python source contents (including uncommitted changes), numerical dependency
versions, devices and thread count. Changed or legacy unsigned runs are moved to
`evaluation-archive/<id>/` together with their previous `results.json`; a fresh
`evaluation/` run is created. This retains old evidence and may require additional
disk space and a full recalibration/recomputation on the first run after upgrading.
Archived records retain their original absolute prediction paths and are kept for
inspection, not resumed in place. Only one evaluator may write to a work directory
at a time.

Metrics additionally verify the current prediction/image bytes, fixation records
and evaluator code before reusing a result. Missing or changed prediction files
are regenerated when resuming inference. Frozen feature caches are namespaced by
implementation and numerical environment, and fitted local caches include image
content and fixation labels. The evidence exporter accepts both the original and
the new signed run format.

`training-runs/retrain-s7/bundle/` is the portable inference export:

```python
from salunblo import Salunblo
model = Salunblo(weights_path="training-runs/retrain-s7/bundle", device="cuda:0")
heatmap = model.predict("new-screen.png")
```

`best.pt` and `last.pt` in stage directories are training checkpoints.
`evaluation/` holds research-format profiles, per-observation provenance and
compressed `log_density` maps. These `profile.pt` files are not the public
`UserProfile.load()` NPZ format. `results.json` holds cohort metrics.

The training evaluator uses macro-user/category upstream metrics. The later
[release benchmark tables](../benchmarks/README.md) use a separate frozen
seven-model comparison with fixation-weighted AUC/sAUC/NSS/NLL and pair-weighted
CC/KLD. Do not treat the two reductions as identical.

See [development](development.md) for synthetic checks of training and export.
Use held-out evaluation to assess prediction quality.
