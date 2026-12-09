# Development

## Install and test

Run from the repository root:

```sh
python -m pip install -e ".[dev]"
python -m ruff check src tests tools examples datasets
python -m ruff format --check src tests tools examples datasets
python -m pytest -ra
python -m pip check
```

Tests cover the API, profile serialization, weight integrity and training helpers.
Run `python -m ruff format src tests tools examples datasets` to apply the shared
formatting rules. Vendored upstream code is excluded from linting and formatting.
Device tests compare pooling and calibration gradients with CPU results. CUDA and
MPS tests skip when the corresponding backend is unavailable. GitHub CI runs on
Linux and Windows with CPU-only PyTorch; GPU checks require compatible hardware.

## GPU checks

The tested Windows GPU configuration uses Python 3.12, PyTorch 2.5.1 and
Torchvision 0.20.1 with CUDA 12.1, including GTX 1080 Ti and RTX 3070:

```sh
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -e ".[dev]"
```

To select one GPU, find its UUID with
`nvidia-smi --query-gpu=name,uuid --format=csv`, then set it before starting Python:

```powershell
$env:CUDA_VISIBLE_DEVICES = '<GPU UUID from nvidia-smi>'
python -c "import torch; print(torch.cuda.get_device_name(0))"
python -m pytest -ra
python tools/check_training.py --devices 0
```

The selected GPU becomes `cuda:0` inside Python. `check_training.py` verifies
training gradients and population-model export with synthetic inputs.

## Test a model bundle

Install `.[dev]` (including psutil for measurements). For a private model,
authenticate with a Hugging Face account that has read access before running the checks.

```sh
python tools/smoke_model.py --device cuda:0 --profile --allow-download --cache-dir output/model-cache --output output/model-smoke --report output/model-smoke/online.json
python tools/smoke_model.py --device cuda:0 --profile --reuse-profile --cache-dir output/model-cache --output output/model-smoke --report output/model-smoke/offline.json
```

The first command downloads missing components, fits an eight-image synthetic
profile, and checks prediction, save/load, selective blur and rejection of a
calibration image as a query. The second starts a fresh process, uses only the
cache and saved profile, and compares its prediction with the first run's saved
reference. Reports include bundle identity, package identity, checks, synchronized
phase timings and sampled process/CUDA memory. They are success receipts, written
only after all checks pass; a failed rerun removes an old receipt at that path.
These are execution checks, not quality or representative runtime benchmarks.

Use `--weights-path /path/to/bundle` to select a local export. Its first use still
needs the DeepGaze source archive; add `--allow-download` once to cache it.
Use `--device cpu` for CPU or `--device mps` on a compatible Mac.

For real-image timing, run `python tools/benchmark_runtime.py --compute --device cuda:0`
after installing `.[benchmark]` and preparing data. See the
[runtime protocol and measurements](../benchmarks/runtime.md). Statistical
personalization evidence is regenerated with `python tools/report_personalization.py`;
the exported evidence contains no raw fixation coordinates or images.

## Maintain architecture documentation

The [architecture guide](architecture.md) and its simplified functional diagram
are the main explanation of the model. Keep the diagram focused on component
roles and data flow. Record tensor shapes and composition equations in the
[implementation reference](architecture-implementation.md).

The approved diagram is generated from code with the Python standard library:

```sh
python tools/build_detailed_architecture_figure.py
```

This writes its HTML viewer and SVG. Re-export the PDF from the viewer after a
visual change, and inspect text placement, arrows and page boundaries. The
[figure-maintenance guide](figures/README.md) lists the output paths, the
supplementary technical figure, PDF settings and packaging expectations.

When changing prediction or calibration behavior, update the architecture guide,
the relevant source-to-component mapping and the diagram if its flow changes.
README and the model guide should continue to point to the functional diagram.

## Maintain the Hugging Face model card

The English card for [luqqasek/Salunblo](https://huggingface.co/luqqasek/Salunblo)
is maintained in [huggingface-model-card.md](huggingface-model-card.md).
It uses the approved functional architecture figure and the existing example
images. Keep its API examples, evaluation protocol, access requirements and
checkpoint information consistent with the source documentation.

With `huggingface_hub` installed and an authenticated account, validate the card
and inspect the exact upload list:

```sh
python tools/publish_model_card.py
```

To publish, use the revision printed by validation as the expected parent:

```sh
python tools/publish_model_card.py --publish --expected-parent CURRENT_HUB_COMMIT
```

The command uploads only the card, two example images and the architecture SVG
and PDF. It validates metadata and Python snippet syntax, checks for concurrent
Hub changes, then downloads and verifies every published file. It also checks
that the other repository files and visibility are unchanged, allowing the Hub
to append storage rules only for the published documentation assets. The publication
receipt is written to `output/huggingface/publication.json`.
Documentation-only updates do not require changing the package's pinned weight
revision. Preview the card's Markdown and figures before publishing.

## Build and validate a release

```sh
python -m build
python -m twine check --strict dist/*.whl dist/*.tar.gz
python tools/check_wheel.py
python tools/check_wheel.py --fresh
python tools/export_source.py
```

`check_wheel.py` checks wheel and source-distribution contents and imports the
installed wheel outside the checkout. The default reuses existing dependencies;
`--fresh` resolves them in a new environment and requires network access.
Use `--dist-dir /path/to/dist` to check a different build directory.

`export_source.py` creates `dist/salunblo-repository.zip`, including documentation,
examples, figures, benchmark tables and CI. Use `--output /path/to/source.zip` to
choose a destination. Weights, datasets, profiles, environments and caches are
excluded from release artifacts.

Before publishing, run the model test against the pinned Hugging Face revision
and confirm CI passes on the release commit. Tag that commit and attach the wheel,
source distribution and SHA-256 checksums to the GitHub Release. Publish the
project-owned weight files and manifest separately; complete training bundles
also contain externally obtained components.

The release workflow verifies that the tag matches the installed package version
and records the tested commit and artifact checksums. While the model is private, configure a repository-scoped read token
as the `HF_TOKEN` Actions secret. Public weights can be validated anonymously.

### Required release validation

The `Release model checks` workflow (`.github/workflows/release-check.yml`) runs
on `v*` tags and can be dispatched on the candidate commit before tagging.
The model step uses **HF_TOKEN** when configured. Without a secret, it downloads
the pinned model anonymously. An inaccessible manifest or weight fails the run.

The release workflow builds and installs the wheel, runs package/tests checks,
then performs full CPU calibration with pinned Hub weights and a fresh-process
offline replay. It rejects imports from the checkout's `src` directory. Only a
successful job uploads `validated-release-<commit>` containing wheel/sdist,
checksums, exact source commit and both model-test receipts. Publish artifacts
from that successful run for the release commit. A successful ordinary
`Package checks` job alone is insufficient release validation.

This workflow provides the validation gate and validated artifacts; it does not
publish a GitHub Release or configure repository rules that restrict manual
publishing. Repository settings and the HF_TOKEN secret are managed separately.
