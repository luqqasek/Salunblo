# Unseen observers: matched FiWi histories

FiWi is outside this bundle's shared-weight training. This is supervised calibration on related webpage images, not zero-shot inference or an in-domain held-out-person split.

11 verified observers; 20 identical support screens per profile; 60 fixed query screens per observer. Every profile uses full personalization, with no small-history fallback.

| Comparison | NSS left | NSS right | Paired difference [95% CI] | Improved / tied / worse |
|---|---:|---:|---|---|
| own − population | 2.038 | 1.728 | +0.310 [+0.203, +0.424] | 11 / 0 / 0 |
| own − wrong | 2.038 | 1.532 | +0.506 [+0.396, +0.613] | 11 / 0 / 0 |

Support screens are selected by a seeded shuffle of common screen groups (seed 20261209), before examining scores. The first 80 groups are reserved globally, matching the history-length experiment; the first 20 form every profile and queries use the remaining groups. RGB hashes, IDs and screen groups must be disjoint. The donor is the next observer in sorted cyclic order, chosen without query labels. The donor and own profiles use the same screens and history length; fixation counts can differ.

Query labels are used only for scoring. Frozen image caches are reused; this experiment does not measure runtime. Metrics use native unsmoothed densities: NSS, full-pixel AUC with half-credit ties, top-40% area retention, and information gain against uniform in bits/fixation. Do not compare scalar values to the smoothed historical control tables.

Equal query images within each observer, then equal observers. Intervals use 10,000 paired observer bootstrap draws, seed 493. They condition on this bundle, these screens, fixed support and donor assignments; donor reuse and shared images are not resampled. They do not measure training-seed or new-image uncertainty and are not simultaneous tests. Per-observer scores and exact selected record IDs are in the evidence JSON.

Reproduce the fixed experiment (omit `--compute` to audit; rerun to resume):

```sh
python tools/benchmark_unseen.py --compute --device cuda:0
python tools/benchmark_unseen.py --summarize
```

Changing the inputs or implementation requires a new `--work` directory. Full in-domain generalization to unseen UEyes/Mobile UI people still requires separate subject-disjoint training and is not claimed here.
