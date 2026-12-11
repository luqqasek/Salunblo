# DeepGaze adaptation versus Salunblo: matched histories and queries

Completed **2026-12-11**: **161 profiles, 3,544 held-out person-image observations
and 634 query images**, using the retrain-s7 bundle. Salunblo scored better than
the tested DeepGaze adaptation on **all six metrics on all five datasets**.
DeepGaze adaptation improved NSS on every dataset, but Salunblo's NSS remained
7.3–25.9% higher. This is a comparison of the tested systems with matched
calibration data, not a claim about every possible DeepGaze fine-tuning recipe.

This run uses
the **same available full histories, query IDs, splits and six-metric evaluator**
as Salunblo's [release comparison](README.md#seven-model-comparison).
[Exact scores and provenance](deepgaze-matched-comparison.json) accompany this
report; [implementation and reproduction](deepgaze-matched-protocol.md) describe
the runner, input audits, feature cache and checkpoint/resume handling.

## Cohort and adaptation

| Dataset | Profiles | Verified people | Query observations | History images per profile |
|---|---:|---:|---:|---:|
| UEyes | 72 | 18 | 742 | 18–70 |
| Mobile UI | 30 | 30 | 938 | 33–86 |
| FiWi | 11 | 11 | 1526 | 10 |
| AdSERP | 47 | 47 | 280 | 10–20 |
| WebSaliency | 1 | 0 | 58 | 353 |

UEyes has category-specific profiles, so profile count is not person count.
WebSaliency has one **pooled dataset profile**, with no verified individual
identities; it measures dataset adaptation, not individual personalization.
UEyes, Mobile UI and WebSaliency use the release `test` queries; FiWi and AdSERP
use `external_validation`, with separate `external_support` histories.

DeepGaze's pinned MSDB adaptation API fits **13 parameters per profile** and a
support-derived KDE spatial prior. Shared backbone and saliency-network weights
stay frozen. The prior uses leave-one-image-out support predictions during
adaptation and all support during query prediction. No query labels enter fitting.
The recipe uses seed 7, Adam at learning rate 0.01, batch size 1, milestones
6/20/24/25/27 and a stopping threshold of 0.00005 (24 epochs). Input images retain
aspect ratio with a maximum side of 1024 pixels and 35 pixels per visual degree;
predictions are evaluated at native geometry. The final epoch is used, without
query-based checkpoint selection. Upstream validation uses support data.

Salunblo and population DeepGaze reference scores are reused from the release's
per-query statistics, checked to reproduce the published aggregates within 1e-12.
Salunblo uses 20/80/all portions of the permitted history in its components;
DeepGaze uses all of it. Equal available history does not require identical
internal processing. Frozen features are cached in FP32 to accelerate fitting;
precision, histories, optimizer settings and epoch count are unchanged.

## All six metrics

Higher is better for AUC, sAUC, NSS and CC; lower for KLD and NLL. NLL is in nats
per fixation, and KLD uses natural logarithms. AUC/sAUC/NSS/NLL are weighted by
fixation events; CC/KLD average person-image observations. All three rows for
each dataset use identical queries and the release reduction, including its
Gaussian kernels, tie treatment and sAUC negatives. Values below are rounded to
six decimals; the JSON retains full precision.

| Dataset | System | AUC ↑ | sAUC ↑ | NSS ↑ | CC ↑ | KLD ↓ | NLL ↓ |
|---|---|---:|---:|---:|---:|---:|---:|
| UEyes | DeepGaze population | 0.751517 | 0.671861 | 0.916542 | 0.267238 | 2.038375 | 13.549273 |
| UEyes | DeepGaze adapted | 0.782691 | 0.669040 | 1.103999 | 0.318007 | 1.733891 | 13.185016 |
| UEyes | Salunblo own | 0.814851 | 0.719523 | 1.384221 | 0.376959 | 1.598599 | 13.015432 |
| Mobile UI | DeepGaze population | 0.688265 | 0.602402 | 0.625641 | 0.229603 | 1.819029 | 12.708685 |
| Mobile UI | DeepGaze adapted | 0.737010 | 0.632788 | 0.920278 | 0.320702 | 1.456184 | 12.231048 |
| Mobile UI | Salunblo own | 0.777743 | 0.697597 | 1.159055 | 0.382517 | 1.350265 | 12.078027 |
| FiWi | DeepGaze population | 0.844950 | 0.737616 | 1.633095 | 0.381059 | 1.610261 | 12.970965 |
| FiWi | DeepGaze adapted | 0.849804 | 0.751437 | 1.702583 | 0.389957 | 1.584655 | 12.925725 |
| FiWi | Salunblo own | 0.866509 | 0.766955 | 1.975684 | 0.441217 | 1.469209 | 12.785952 |
| AdSERP | DeepGaze population | 0.791711 | 0.533513 | 0.995571 | 0.114559 | 3.518023 | 14.504870 |
| AdSERP | DeepGaze adapted | 0.951481 | 0.564936 | 3.042153 | 0.340460 | 2.035106 | 13.019257 |
| AdSERP | Salunblo own | 0.956991 | 0.616005 | 3.264050 | 0.364527 | 1.926463 | 12.909782 |
| WebSaliency | DeepGaze population | 0.838890 | 0.763903 | 1.519294 | 0.690510 | 0.515737 | 12.925389 |
| WebSaliency | DeepGaze adapted | 0.848149 | 0.760293 | 1.632056 | 0.730749 | 0.430814 | 12.811143 |
| WebSaliency | Salunblo own | 0.857542 | 0.778582 | 1.756263 | 0.786107 | 0.362502 | 12.738137 |

## What adaptation improves

Against population DeepGaze on these same queries, adaptation improves AUC,
NSS, CC, KLD and NLL on every dataset. sAUC improves on Mobile UI, FiWi and
AdSERP, but decreases slightly on UEyes and WebSaliency. All six point estimates
improve on FiWi; only its sAUC gain has a 95% observer-bootstrap interval excluding zero.
All six gains on Mobile UI have intervals excluding zero. UEyes and AdSERP have
intervals excluding zero for five metrics, with sAUC the exception.

Salunblo nevertheless has the better point estimate in all **30 dataset/metric
comparisons**. On the four datasets with verified users, all **24** paired 95%
intervals against adapted DeepGaze exclude zero in Salunblo's favor. These are
individual intervals **without correction for multiple comparisons**.

## Paired differences and uncertainty

Delta is **adapted DeepGaze minus the comparison system**: positive favors
adapted DeepGaze for AUC/sAUC/NSS/CC; negative favors it for KLD/NLL.
Intervals use 10,000 paired observer-cluster bootstrap draws, seed 493, preserving
the release's fixation/person-image weighting and grouping all UEyes categories
of a person together. There are 18 UEyes, 30 Mobile UI, 11 FiWi and 47 AdSERP
observer clusters. No observer interval is computed for pooled WebSaliency.

| Dataset | Comparison | Metric | Delta | 95% CI |
|---|---|---|---:|---|
| UEyes | Salunblo own | AUC | -0.032160 | [-0.036932, -0.027316] |
| UEyes | Salunblo own | sAUC | -0.050483 | [-0.058804, -0.041495] |
| UEyes | Salunblo own | NSS | -0.280222 | [-0.325366, -0.233739] |
| UEyes | Salunblo own | CC | -0.058952 | [-0.067578, -0.049209] |
| UEyes | Salunblo own | KLD | 0.135291 | [0.109849, 0.158182] |
| UEyes | Salunblo own | NLL | 0.169584 | [0.141672, 0.194426] |
| UEyes | DeepGaze population | AUC | 0.031174 | [0.021219, 0.040899] |
| UEyes | DeepGaze population | sAUC | -0.002821 | [-0.010374, 0.004196] |
| UEyes | DeepGaze population | NSS | 0.187457 | [0.138747, 0.235025] |
| UEyes | DeepGaze population | CC | 0.050769 | [0.038585, 0.062392] |
| UEyes | DeepGaze population | KLD | -0.304484 | [-0.358174, -0.252098] |
| UEyes | DeepGaze population | NLL | -0.364258 | [-0.431073, -0.298448] |
| Mobile UI | Salunblo own | AUC | -0.040733 | [-0.047411, -0.034249] |
| Mobile UI | Salunblo own | sAUC | -0.064810 | [-0.074387, -0.055210] |
| Mobile UI | Salunblo own | NSS | -0.238777 | [-0.278472, -0.200391] |
| Mobile UI | Salunblo own | CC | -0.061815 | [-0.071640, -0.052578] |
| Mobile UI | Salunblo own | KLD | 0.105918 | [0.085537, 0.127630] |
| Mobile UI | Salunblo own | NLL | 0.153021 | [0.122695, 0.183675] |
| Mobile UI | DeepGaze population | AUC | 0.048746 | [0.034496, 0.064163] |
| Mobile UI | DeepGaze population | sAUC | 0.030386 | [0.016481, 0.046092] |
| Mobile UI | DeepGaze population | NSS | 0.294636 | [0.218613, 0.374432] |
| Mobile UI | DeepGaze population | CC | 0.091099 | [0.067730, 0.114601] |
| Mobile UI | DeepGaze population | KLD | -0.362845 | [-0.433788, -0.290323] |
| Mobile UI | DeepGaze population | NLL | -0.477637 | [-0.572930, -0.383745] |
| FiWi | Salunblo own | AUC | -0.016705 | [-0.026230, -0.008881] |
| FiWi | Salunblo own | sAUC | -0.015518 | [-0.034057, -0.001473] |
| FiWi | Salunblo own | NSS | -0.273101 | [-0.418857, -0.148809] |
| FiWi | Salunblo own | CC | -0.051259 | [-0.073783, -0.029994] |
| FiWi | Salunblo own | KLD | 0.115446 | [0.069121, 0.161847] |
| FiWi | Salunblo own | NLL | 0.139773 | [0.078836, 0.207198] |
| FiWi | DeepGaze population | AUC | 0.004854 | [-0.001822, 0.011487] |
| FiWi | DeepGaze population | sAUC | 0.013822 | [0.002084, 0.025196] |
| FiWi | DeepGaze population | NSS | 0.069488 | [-0.040237, 0.190717] |
| FiWi | DeepGaze population | CC | 0.008898 | [-0.012518, 0.032728] |
| FiWi | DeepGaze population | KLD | -0.025606 | [-0.082332, 0.032913] |
| FiWi | DeepGaze population | NLL | -0.045240 | [-0.107728, 0.019211] |
| AdSERP | Salunblo own | AUC | -0.005510 | [-0.008610, -0.003232] |
| AdSERP | Salunblo own | sAUC | -0.051069 | [-0.081443, -0.027407] |
| AdSERP | Salunblo own | NSS | -0.221896 | [-0.417509, -0.045174] |
| AdSERP | Salunblo own | CC | -0.024066 | [-0.042269, -0.007312] |
| AdSERP | Salunblo own | KLD | 0.108643 | [0.068321, 0.149570] |
| AdSERP | Salunblo own | NLL | 0.109476 | [0.061678, 0.163014] |
| AdSERP | DeepGaze population | AUC | 0.159770 | [0.141900, 0.179557] |
| AdSERP | DeepGaze population | sAUC | 0.031423 | [-0.019299, 0.088595] |
| AdSERP | DeepGaze population | NSS | 2.046582 | [1.736961, 2.494028] |
| AdSERP | DeepGaze population | CC | 0.225902 | [0.193242, 0.265630] |
| AdSERP | DeepGaze population | KLD | -1.482916 | [-1.700068, -1.292681] |
| AdSERP | DeepGaze population | NLL | -1.485613 | [-1.686710, -1.304707] |
| WebSaliency | — | — | — | Pooled dataset; no observer interval |

## Interpretation and limits

The supported conclusion is that **Salunblo gives better held-out predictions
than this 13-parameter DeepGaze-plus-KDE adaptation under the matched release
protocol**. The comparison controls the available calibration history, query
membership and evaluator, but not earlier shared-weight training exposure.
Salunblo has project-trained components and incorporates DeepGaze itself.
These are supervised calibration results, not zero-shot or official leaderboard
scores, and they do not establish superiority over full-network fine-tuning.

The before/after DeepGaze rows measure the gain from its adaptation procedure.
Ranking the isolated personalization mechanisms would also require each
system's own unpersonalized baseline under this same protocol. The separate
[Salunblo controls](personalization-controls.md) and [unseen-observer study](unseen-observers.md)
provide complementary evidence, but use different protocols and must not be
substituted numerically into this table. WebSaliency should be discussed
separately as pooled dataset adaptation.

Bootstrap intervals condition on the fixed images, histories and fitted models;
they do not cover training-seed or split uncertainty. There was one adaptation
seed and recipe. Counts include every planned query, with no incomplete profiles.

## Evidence and reproduction

The [evidence JSON](deepgaze-matched-comparison.json) contains the exact scores,
paired intervals, cohort counts, recipe, metric contract, environment, code and
weight hashes, plus SHA-256 digests of the source run's results, plan and resume
records. The local source is `runs/deepgaze_salunblo_fast` in the parent research
workspace. The complete plan, per-query statistics and checkpoints remain there;
datasets and personal histories are not redistributed in this repository.

The final validation checked 161 completion records and 3,544 unique query
records, independently reproduced all six adapted-model aggregates and matched
the published reference scores within 1e-12. Neither model was retrained to
prepare this document.

The repository now includes [the fitting and comparison runner](../tools/benchmark_deepgaze.py),
its supporting modules and [baseline sufficient statistics](deepgaze-release-reference.json.gz).
The [protocol guide](deepgaze-matched-protocol.md) explains installation, required
release data and weights, progress reporting and resuming. No parent-workspace
scripts are needed. The runner reuses the verified baseline statistics and fits
DeepGaze on the original histories; datasets, personal histories and large
checkpoints are not redistributed. The original run's code hashes remain in the
evidence JSON as provenance; the packaged implementation has its own code contract.
