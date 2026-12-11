# DeepGaze adaptation on the Salunblo release protocol

This experiment uses the **same permitted calibration histories, held-out queries
and six-metric reduction** as the [release comparison](README.md#seven-model-comparison).
The completed run contains 161 profiles and 3,544 query observations.
See the [measured comparison](deepgaze-matched-comparison.md) and
[evidence JSON](deepgaze-matched-comparison.json).

## Run from this repository

The standalone repository includes [tools/benchmark_deepgaze.py](../tools/benchmark_deepgaze.py)
and its helpers. No scripts from a parent research workspace are required.
Use a checkout or source archive; these research tools are not installed as a
command by the wheel. Windows with native PyTorch and Linux are supported.
Run the following commands from the Salunblo root in an environment with the
appropriate PyTorch build for your GPU:

```console
python -m pip install -e ".[deepgaze-benchmark]"
python tools/benchmark_deepgaze.py --verify-reference
```

The second command needs neither datasets nor a GPU. It verifies the bundled
[reference statistics](deepgaze-release-reference.json.gz) and reproduces all six
published metrics for Salunblo and population DeepGaze within 1e-12. The archive
contains per-query metric sums, counts and opaque query/image IDs, without images
or fixation coordinates. It supplies the baselines for paired comparisons, so
those two systems do not need to be rerun.

Fitting additionally requires the original release artifacts:

- `datasets/prepared/native-v1`: prepared images, observations, histories and audit;
- `training-runs/retrain-s7`: the completed source evaluation (`results.json`,
  `evaluation/*/job.json` and `complete.json`) and its verified `bundle/` weights;
- the checksum-pinned DeepGaze source ZIP already in the Salunblo cache, or its
  path supplied with `--archive`.

These large or access-restricted artifacts are **not included in Git**. A fresh
clone and model weights alone are insufficient to reproduce this exact cohort.
The [data guide](../datasets/README.md) and [training guide](../docs/training.md)
describe data preparation and training. A different preparation or training run
is not silently substituted for this published release. The runner verifies the
original cohort, saved histories, source completion records, images and weights.
Use `--prepared` and `--source-run` when the required artifacts are stored elsewhere.

```console
# Full input audit; no fitting.
python tools/benchmark_deepgaze.py

# Fit profiles, score all queries, and write the three-model comparison.
python tools/benchmark_deepgaze.py --compute --device cuda:0

# Repeat to resume, optionally changing the RAM cache budget in GiB.
python tools/benchmark_deepgaze.py --compute --cache-gb 8

# Finish one pending profile and stop, retaining the complete experiment plan.
python tools/benchmark_deepgaze.py --compute --stop-after-profiles 1

# Separate technical smoke run: one full history, two query observations.
python tools/benchmark_deepgaze.py --compute --profile-limit 1 --query-limit 2 --output output/deepgaze-smoke
```

## Progress, acceleration and resuming

The default output is `output/deepgaze-matched/`, excluded from Git. Console
updates and `status.json` show the current stage, completed and remaining
profiles/queries, fitting epochs, elapsed time and approximate ETA. ETA is
estimated from measured work and history sizes; it is unavailable before enough
work has completed and can vary as profiles change.

Acceleration is enabled by default. Frozen CLIP/DINO native features are cached
in CPU RAM in FP32, before learned mixing and interpolation. The default budget
is 16 GiB; `--cache-gb` limits feature storage, not total process memory. Images
that do not fit are computed normally. The cache is rebuilt after interruption.
No quantization, reduced histories or changed optimization recipe is used.
`--no-fast` disables this optimization for a separate run.

Small checkpoints preserve the learned head, optimizer, scheduler and Torch RNG;
frozen weights are restored from the pinned bundle. Repeating the same command
resumes saved epochs and skips scored queries. An interruption can lose work
since the last saved epoch/query. `--stop-after-profiles` stops at a profile boundary.
The progress-log reader permits Windows atomic log replacement while monitoring.

Code, data, weights, fitting recipe and environment are fingerprinted. Changing
them requires a new output directory; changing the RAM budget does not. This
repository runner starts its own outputs and does not migrate contracts from
previous workspace-specific scripts. Partial and smoke runs are not full benchmark
results. Smoke options require a separate output directory.

## Matched histories and splits

| Dataset | Profiles | Verified people | Query observations | History images |
|---|---:|---:|---:|---:|
| UEyes | 72 | 18 | 742 | 18?70 |
| Mobile UI | 30 | 30 | 938 | 33?86 |
| WebSaliency | 1 | 0 | 58 | 353 |
| FiWi | 11 | 11 | 1,526 | 10 |
| AdSERP | 47 | 47 | 280 | 10?20 |

UEyes, Mobile UI and WebSaliency use `test`; FiWi and AdSERP use
`external_validation`. Every profile receives the exact ordered `full` list of
its saved Salunblo `own` job, checked against `histories.json`. UEyes categories
remain separate profiles. Support must belong to `train` or `external_support`,
the correct dataset and verified owner. Image IDs, RGB hashes, screen groups and
paths must be disjoint from all held-out queries of that job. Query labels enter
scoring only. Identical RGB images share a stimulus for leave-one-image-out KDE;
all their support fixation records are retained.

Salunblo uses 20/80/all portions of this permitted history in its components;
DeepGaze fits its parameters and prior on all of it. Equal available data do not
imply identical internal use. WebSaliency has pooled fixation records without
verified identities, so it measures **dataset adaptation**, not individual
personalization.

## Fitting recipe and metric contract

The model uses the release bundle's frozen DeepGaze/CLIP/DINO weights and the
Salunblo adapter's minimum 32-pixel backbone sides. Images retain aspect ratio,
with the longest side capped at 1024 pixels and geometry of 35 pixels per degree.
Predictions return to native image dimensions before scoring.

The pinned upstream `adapt_dataset_parameters` fits 13 parameters per profile.
The support-only KDE uses leave-one-image-out densities during fitting and all
support for query prediction. Seed 7, Adam learning rate 0.01, batch size 1,
milestones 6/20/24/25/27 and minimum learning rate 0.00005 give 24 training epochs.
Final-epoch weights are used. Upstream validation defaults to support and is not
an independent generalization estimate. No query-based model selection occurs.
The API's imports resolve to the pinned archive; sparse fixation indices use
int64 on Windows without changing coordinates or counts.

[deepgaze_metrics.py](../tools/deepgaze_metrics.py) preserves the release evaluator:
AUC/sAUC/NSS/NLL are fixation-weighted; CC/KLD average person-image observations.
AUC uses full-pixel negatives with half credit for ties. sAUC uses evaluated
fixations from other image contents in the same dataset/split, rescaled to the
target dimensions, including the full cohort during smoke tests. CC/KLD use
empirical Gaussian sigma 23.99 (reflect) and prediction sigma 24 (constant).
NLL is native normalized log-density in nats per fixation; KLD is empirical-to-
predicted KL with the release's regularizers. Undefined scores fail explicitly.

The baseline archive must match the exact audited query membership and reproduce
the published metrics. Paired differences are adapted DeepGaze minus each
baseline. Percentile 95% intervals use 10,000 observer bootstrap draws, seed 493,
retaining fixation/person-image weighting and grouping all categories of one
observer. No observer interval is computed for pooled WebSaliency. Intervals
condition on fixed histories, images and fitted models, do not capture training-
seed or split uncertainty, and have no multiple-comparison adjustment.

## Outputs and interpretation

The output folder contains `contract.json`, `plan.json`, `audit.json`,
`execution.json` and `status.json`; profile priors, checkpoints and per-query
statistics live under `profiles/`. After completion, `results.json`, `metrics.csv`
and `comparison.md` report all three models and paired intervals.

The checked-in results describe the completed 2026-12-11 run. Its original code
hashes remain in the evidence JSON; moving the implementation into this repository
does not retroactively change that provenance. Shared-weight training exposure
still differs between the systems, and Salunblo incorporates DeepGaze. This is a
comparison of supervised calibration systems under matched support and scoring,
not a claim about full-network fine-tuning or isolated causal contributions of
personalization mechanisms. See the [comparison limitations](deepgaze-matched-comparison.md).
