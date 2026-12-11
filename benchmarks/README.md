# Benchmarks

The release includes several complementary checks. Their cohorts and metric
reductions differ; compare scores only within the stated protocol.

- [Personalization controls](personalization-controls.md): own, population and
  screen-matched wrong-person profiles; paired observer intervals and gains/losses.
- [Unseen-observer FiWi controls](unseen-observers.md): full profiles fitted on
  20 identical screens per person, with frozen shared weights and disjoint queries.
- [Public API runtime and memory](runtime.md): 8/20/80-image calibration, warm
  prediction, RAM/VRAM, profile size and reproducible machine details.
- [History-length experiment](#history-length-experiment): nested histories on
  fixed queries, with paired uncertainty.
- [Seven-model comparison](#seven-model-comparison): systems receiving different
  inputs, with the original release metric contract.
- [Matched DeepGaze adaptation](deepgaze-matched-comparison.md): completed
  comparison on the same histories and queries, all six metrics, paired
  observer intervals and machine-readable results for 161 profiles.
- [Matched DeepGaze adaptation protocol](deepgaze-matched-protocol.md): a runner
  using the release's exact full histories, query cohort and six-metric reduction,
  with paired observer intervals; reproduction and implementation details for
  the completed matched comparison.

## History length experiment

### Measured results

Completed 2026-12-09: 210 observer/history jobs and 7,336 query predictions on
an RTX 3070, using the frozen retrain-s7 bundle and support seed 7.

![Quality versus personal history length, with 95% observer-bootstrap intervals](history-length.png)

| History images | Mobile UI NSS | FiWi NSS | Mobile UI AUC | FiWi AUC |
|---:|---:|---:|---:|---:|
| 0 | 0.7578 | 1.7277 | 0.7138 | 0.8502 |
| 1 | 0.7578 | 1.7277 | 0.7138 | 0.8502 |
| 5 | 0.7789 | 1.7410 | 0.7195 | 0.8513 |
| 10 | 1.1045 | 1.9927 | 0.7694 | 0.8687 |
| 20 | 1.1660 | 2.0340 | 0.7781 | 0.8708 |
| 40 | 1.1812 | 2.0449 | 0.7804 | 0.8719 |
| 80 | 1.1875 | 2.0546 | 0.7818 | 0.8722 |

At 80 images, NSS improves by **56.7% in Mobile UI** and **18.9% in FiWi**
relative to no history. The paired absolute NSS gains are 0.430
(95% observer-bootstrap CI 0.334–0.522) and 0.327 (0.226–0.438), respectively.
Fixation retention at 40% image area rises from 72.26% to 81.25% in Mobile UI
and from 90.73% to 93.30% in FiWi.

The mean curves show diminishing returns after 20 images: increasing history
from 20 to 80 adds only 0.022 NSS in Mobile UI and 0.021 in FiWi. Twenty images
already capture approximately 95% and 94% of the respective observed NSS gains
at 80. This is a result for these fixed cohorts and one support seed, not a
universal sufficient history length. The 5-to-10 jump also activates the full
profile; it cannot be attributed solely to five additional examples.

[Exact scores, per-observer results and provenance](history-length.json) ·
[All four metrics and paired confidence intervals (CSV)](history-length.csv).
Annotation-only source edits during the run are audited in the JSON: executable
ASTs match the measured source. The raw hashes remain unchanged as evidence;
reproducing after such source edits requires a fresh `--work` directory.

### Run the experiment

From the repository root:

```powershell
.\.venv-training\Scripts\python.exe -m pip install ".[benchmark]"
.\.venv-training\Scripts\python.exe tools/benchmark_history.py --compute --work training-runs/history-length-reproduction
```

The script uses `datasets/prepared/native-v1` and the frozen
`training-runs/retrain-s7/bundle` by default. Override `--prepared` and `--bundle`
for another matching prepared corpus/bundle. Omit `--compute` to audit inputs.
Progress includes the current observer, calibration stage and estimated remaining
time. Repeat the command to resume completed jobs and profiles. Changes to data,
model, code or experiment options require a new `--work` directory.
Only one process can use a work directory at a time.

### Protocol

The experiment uses **0, 1, 5, 10, 20, 40 and 80 distinct history images**, not
fixation counts. Short histories are nested prefixes of a seeded shuffle of
the same observer's support images. Query images and observers stay fixed across
all lengths. Shared network weights are frozen; each history is fitted separately.
The short calibration uses at most 20 images, feature memory at most 80, and
local adaptation all available history images.
This is a controlled model ablation: support order follows the benchmark seed,
rather than rerunning the public API's hash-based shuffle separately at each size.

The audited full cohort has 19 Mobile UI observers, 388 query observations on
38 images (3,313 fixations), and 11 FiWi observers, 660 query observations on
60 images (11,718 fixations). Each observer contributes one prepared record per
screen group, chosen in manifest order. Eleven Mobile UI observers lack 80
eligible support groups and are excluded at **every** history length.

- **In-domain: Mobile UI**, prepared training images for history and test images
  for queries. Only observers with at least 80 unique training screen groups are
  eligible. This estimates performance on the 19 eligible observers with long
  available histories.
- **Out-of-domain: FiWi**, excluded from Salunblo's retrain-s7 fitting data but
  still a related webpage domain. The original 10-image support split cannot
  answer the 80-image question. This experiment reserves 80 common screen groups
  globally using seed 20261209, then tests on remaining screens. It never uses a
  query screen as another person's support. This is a new, supervised external
  calibration protocol, not the FiWi row in the seven-model comparison below.
  In/out-of-domain here is relative to that retraining corpus.
- RGB hashes, image IDs and screen groups are checked for support/query overlap.
  Only the same verified person's fixations enter their profile. Query labels
  are supplied exclusively to scoring, never to the prediction provider.
- Small histories use the **existing training evaluator's** semantics: 0 and 1
  use the population model; 5 uses local D100 adaptation without the full
  composition; 10 and above use full personalization. Thus 0 and 1 are an
  intentional identical baseline. The public `create_profile()` still rejects
  fewer than eight images; the 5-image point is an internal model ablation.

### Metrics and uncertainty

The four metrics are NSS, full-pixel ROC AUC (half credit for ties), fixation
retention in the top 40% of pixels, and information gain against a uniform map
in bits/fixation. These use native, **unsmoothed** probability maps and floor
pixel coordinates. They are separate from the smoothed upstream protocol below;
do not compare scalar values between the two tables. Retention uses stable raster
order for tied pixels. Higher is better for all four metrics.

Reduction gives equal weight to images within each observer, then to support
seeds, then to observers. The reported run uses support seed 7; use
`--seeds 7 17 27 --work training-runs/history-length-3seeds` for repeated support
sampling. Published JSON includes per-observer results and exact selected record
IDs. Shading is a percentile 95% confidence interval from 10,000 observer
bootstrap draws (seed 493). CSV also includes **paired differences versus zero
history and their intervals**. These intervals condition on the fixed images,
support selection and trained bundle. The support seeds are not independent people.

### Outputs and resuming

On completion, the script writes `history-length.json`,
`history-length.csv` and `history-length.png` to this directory. Profiles,
per-query scores, the resumable plan and `status.json` stay under the ignored
`--work` directory (default `training-runs/history-length/`); frozen image caches use the existing training
cache (`--cache-work`). Identical short-profile fits are reused within an observer;
full-history-dependent calibration is recomputed. This is a quality experiment,
using cached image features. No native prediction maps or raw datasets are exported.
Use `--plot-only` to redraw the saved curve without loading the model.
For a technical check, use a separate output/work directory:

```powershell
.\.venv-training\Scripts\python.exe tools/benchmark_history.py --compute --user-limit 1 --query-limit 2 --work training-runs/history-smoke --output output/history-smoke
```

The benchmark script and small results are included in source distributions;
matplotlib is an optional `benchmark` dependency, not an inference dependency.

## Seven-model comparison

Completed local evaluation of the retrain-s7 bundle, 2026-11-20. Seven models were evaluated on the same frozen query observations. Salunblo uses the observer's permitted history; external baseline models do not receive that history. This is an adapted-system comparison, not an equal-input architecture ablation. The tables report the retrain-s7 run.

### Cohort

| Dataset | Query observations | Images | Verified observers | Fixations |
|---|---:|---:|---:|---:|
| adserp | 280 | 280 | 47 | 3426 |
| fiwi | 1526 | 149 | 11 | 27181 |
| mobile_ui | 938 | 39 | 30 | 8055 |
| ueyes | 742 | 108 | 18 | 11215 |
| websaliency | 58 | 58 | 0 | 17624 |

UEyes/Mobile UI/WebSaliency use their locally prepared test splits. FiWi and AdSERP use external query partitions after supervised support selection; they are not zero-shot or official leaderboard scores. WebSaliency records pool fixations per image, and its Salunblo result uses a dataset profile, not an individual identity. Training exposure differs across systems. UEyes includes desktop, mobile, webpage and poster categories.

### Protocol and evidence

`results.json` contains exact scores, model signatures, evaluated bundle hash and the metric contract; `cohort-summary.json` records denominators and source hashes. Each metric also has a CSV. The bundle manifest SHA-256 is `8f397c1b8ee0b96cd6a9ddd2b38feb4d73d8cb11893ff7654c7ea66cc2b016a5`.

AUC uses full-pixel negatives with half credit for ties. sAUC uses fixations from other image contents in the same dataset/split, with rescaled coordinates. AUC/sAUC/NSS/NLL aggregate over fixations; CC/KLD average person-image records. CC/KLD use empirical Gaussian sigma 23.99 px and probability-prediction sigma 24 px; classical saliency maps remain unchanged. NLL uses normalized native log-densities; classical scores are converted to densities with a fixed 1e-12 uniform mixture. NLL/KLD use natural logarithms. These details matter when comparing with other published metrics.

The included training evaluator can regenerate Salunblo predictions, but its default macro-user reduction differs from these tables. Do not substitute its scalar scores for this protocol. Raw source data must be obtained separately via [dataset preparation](../datasets/README.md).

Higher is better for AUC, sAUC, NSS and CC; lower for KLD and NLL. These scores do not measure inference speed.

### AUC

| Model | UEyes | MobileUI | WebSaliency | FiWI | AdSERP |
|---|---:|---:|---:|---:|---:|
| DeepGaze MSDB | 0.751517 | 0.688265 | 0.838890 | 0.844950 | 0.791711 |
| UNISAL-MIT1003 | 0.755816 | 0.691350 | 0.817899 | 0.810293 | 0.784836 |
| TranSalNet Dense - SALICON | 0.737527 | 0.689850 | 0.782766 | 0.793825 | 0.801409 |
| MediaAttention Ads v1 | 0.806836 | 0.708664 | 0.813924 | 0.805959 | 0.918574 |
| UMSI++ | 0.836871 | 0.709018 | 0.820127 | 0.811738 | 0.910797 |
| SUM (UI) | 0.804048 | 0.706701 | 0.810821 | 0.837991 | 0.928378 |
| Salunblo (own, individual) | 0.814851 | 0.777743 | 0.857542 | 0.866509 | 0.956991 |

### sAUC

| Model | UEyes | MobileUI | WebSaliency | FiWI | AdSERP |
|---|---:|---:|---:|---:|---:|
| DeepGaze MSDB | 0.671861 | 0.602402 | 0.763903 | 0.737616 | 0.533513 |
| UNISAL-MIT1003 | 0.661749 | 0.606191 | 0.726635 | 0.679038 | 0.554916 |
| TranSalNet Dense - SALICON | 0.636703 | 0.594014 | 0.683002 | 0.651790 | 0.539739 |
| MediaAttention Ads v1 | 0.714397 | 0.615211 | 0.724568 | 0.683464 | 0.546130 |
| UMSI++ | 0.758415 | 0.613120 | 0.741274 | 0.692843 | 0.524797 |
| SUM (UI) | 0.692863 | 0.589932 | 0.706559 | 0.715554 | 0.536598 |
| Salunblo (own, individual) | 0.719523 | 0.697597 | 0.778582 | 0.766955 | 0.616005 |

### NSS

| Model | UEyes | MobileUI | WebSaliency | FiWI | AdSERP |
|---|---:|---:|---:|---:|---:|
| DeepGaze MSDB | 0.916542 | 0.625641 | 1.519294 | 1.633095 | 0.995571 |
| UNISAL-MIT1003 | 0.938174 | 0.622407 | 1.376799 | 1.390245 | 0.966091 |
| TranSalNet Dense - SALICON | 0.918098 | 0.705824 | 1.222397 | 1.275384 | 1.295768 |
| MediaAttention Ads v1 | 1.334120 | 0.775722 | 1.361245 | 1.260089 | 2.415085 |
| UMSI++ | 1.580085 | 0.805798 | 1.441297 | 1.340525 | 2.043187 |
| SUM (UI) | 1.344073 | 0.724241 | 1.327918 | 1.617281 | 2.445806 |
| Salunblo (own, individual) | 1.384221 | 1.159055 | 1.756263 | 1.975684 | 3.264050 |

### CC

| Model | UEyes | MobileUI | WebSaliency | FiWI | AdSERP |
|---|---:|---:|---:|---:|---:|
| DeepGaze MSDB | 0.267238 | 0.229603 | 0.690510 | 0.381059 | 0.114559 |
| UNISAL-MIT1003 | 0.266522 | 0.233509 | 0.634136 | 0.330964 | 0.116132 |
| TranSalNet Dense - SALICON | 0.256611 | 0.240349 | 0.572933 | 0.319829 | 0.151952 |
| MediaAttention Ads v1 | 0.364736 | 0.275537 | 0.657205 | 0.324379 | 0.271723 |
| UMSI++ | 0.425093 | 0.271712 | 0.680224 | 0.336216 | 0.235969 |
| SUM (UI) | 0.367115 | 0.240874 | 0.628612 | 0.397680 | 0.278074 |
| Salunblo (own, individual) | 0.376959 | 0.382517 | 0.786107 | 0.441217 | 0.364527 |

### KLD

| Model | UEyes | MobileUI | WebSaliency | FiWI | AdSERP |
|---|---:|---:|---:|---:|---:|
| DeepGaze MSDB | 2.038375 | 1.819029 | 0.515737 | 1.610261 | 3.518023 |
| UNISAL-MIT1003 | 2.050823 | 1.854190 | 0.674497 | 1.792923 | 3.729995 |
| TranSalNet Dense - SALICON | 1.999641 | 1.663460 | 0.765308 | 1.818269 | 3.425473 |
| MediaAttention Ads v1 | 1.629231 | 1.595527 | 0.548593 | 1.739557 | 2.725154 |
| UMSI++ | 1.532788 | 1.659164 | 0.544655 | 1.731593 | 2.799883 |
| SUM (UI) | 1.714572 | 1.871877 | 0.644413 | 1.586016 | 2.491762 |
| Salunblo (own, individual) | 1.598599 | 1.350265 | 0.362502 | 1.469209 | 1.926463 |

### NLL

| Model | UEyes | MobileUI | WebSaliency | FiWI | AdSERP |
|---|---:|---:|---:|---:|---:|
| DeepGaze MSDB | 13.549273 | 12.708685 | 12.925389 | 12.970965 | 14.504870 |
| UNISAL-MIT1003 | 13.524972 | 12.793481 | 13.099960 | 13.188285 | 14.756817 |
| TranSalNet Dense - SALICON | 13.417016 | 12.421186 | 13.222267 | 13.260996 | 14.443460 |
| MediaAttention Ads v1 | 13.046975 | 12.398215 | 13.008330 | 13.184921 | 13.703208 |
| UMSI++ | 12.911616 | 12.395038 | 12.994070 | 13.151608 | 13.808373 |
| SUM (UI) | 13.136592 | 12.610146 | 13.091269 | 13.003507 | 13.485013 |
| Salunblo (own, individual) | 13.015432 | 12.078027 | 12.738137 | 12.785952 | 12.909782 |
