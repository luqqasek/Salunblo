# Public API runtime and memory

Measured on real Mobile UI images with local weights and the public `Salunblo` API. Each history size runs in a fresh subprocess. These are engineering measurements for one observer and one machine, not universal hardware requirements.

| History images | Calibration (s) | Warm prediction median / p95 (s) | Peak process RAM (GiB) | Peak CUDA allocated / reserved (GiB) | Profile (MiB) |
|---:|---:|---|---:|---|---:|
| 8 | 40.79 | 1.158 / 1.276 | 4.12 | 2.88 / 4.24 | 5.48 |
| 20 | 58.84 | 1.176 / 1.285 | 4.14 | 2.89 / 4.25 | 13.41 |
| 80 | 146.41 | 1.289 / 1.393 | 4.21 | 2.96 / 4.28 | 45.08 |

Hardware: **NVIDIA GeForce RTX 3070**, AMD64 Family 25 Model 33 Stepping 2, AuthenticAMD, 63.9 GiB system RAM. Windows-11-10.0.26300-SP0; Python 3.12.12; PyTorch 2.5.1+cu121; torchvision 0.20.1+cu121; 2 CPU threads.

The JSON records every trial, native image dimensions, fixation counts, package versions, bundle fingerprint and input/code hashes. Five fixed query screens are repeated three times by default; p95 is descriptive for this small sample. The history prefixes contain 8, 20 and 80 distinct training screens from one verified observer. The source setting is the public default `pooled`.

Calibration includes extraction of image features and all profile fitting; images are decoded before timing. No disk feature cache or previously fitted profile is used. Warm prediction keeps the networks loaded but recomputes image features. Profile serialization is outside calibration timing. Cold-prediction timing includes loading and verifying local weights, but excludes downloads and Python imports. Operating-system file caches are not flushed.

RAM is process RSS sampled every 10 ms and can miss short spikes. CUDA numbers are this process's PyTorch allocator peaks, synchronized at phase boundaries; reserved memory includes allocator caching. They exclude driver/context and other processes and are not an exact minimum VRAM requirement. CPU and MPS performance are not inferred from these GPU measurements.

Run on your machine (audit first; measurements overwrite only this tool's results):

```sh
python tools/benchmark_runtime.py
python tools/benchmark_runtime.py --compute --device cuda:0 --counts 8 20 80
```

Install `.[benchmark]` for psutil. Use `--device cpu`, `--device mps`, `--threads`, `--repeats`, `--prepared`, `--bundle`, `--work` and `--output` as needed. CPU calibration may take much longer. Timing runs should be made with the selected device otherwise idle; the script does not claim to control system-wide contention.
