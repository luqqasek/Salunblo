# Run Salunblo

Run these commands from the repository root after `python -m pip install .`.

## Predict an image

```sh
python examples/predict.py
python examples/predict.py --image screen.png --device cuda:0 --output output/screen
```

Without a profile, the model predicts population attention. The included image
comes from UEyes. The first call downloads weights; use
`--weights-path /path/to/bundle` to select an existing bundle.

Outputs: a normalized `attention.npy`, blue-to-red overlay `heatmap.png`, binary
`mask.png`, and gray/feathered `blurred.png`. `--visible-percent 40` selects 40% of
image pixels before feathering. Rendered colors are for inspection; use the NPY
array for calculations. Color intensity uses a square-root display transform.

## Create a personal profile

Create `history.json`: a JSON list with **at least eight** entries. Each entry has
an image path relative to the JSON file and pixel fixation coordinates:

```json
[
  {"image": "calibration/screen-01.png", "fixations": [[123, 45], [210, 80]]},
  {"image": "calibration/screen-02.png", "fixations": [[90, 120], [110, 140]]}
]
```

The two entries above illustrate the schema; add at least six more distinct images.
Use measured fixations from the same person. The target image must not occur in the
history, including alternate crops of the same screen.

```sh
python examples/personalize.py --history history.json --device cuda:0 --output output/person.npz
python examples/predict.py --image new-screen.png --profile output/person.npz --device cuda:0
```

The default calibration source is `pooled`. `--source ueyes` and `--source mobile_ui`
select source-specific calibration centers. `auto`, `cpu`, `cuda:0` and `mps` are
valid devices when the corresponding backend is available. Calibration is much
more expensive than loading an existing profile. Keep the resulting NPZ file.

`create_profile()` uses nested subsets of that same history: up to 20 images for
personal corrections, up to 80 for content memory, and all images for local
adaptation. Shared network weights stay frozen. Later predictions only need the
new image and saved NPZ profile; they do not need new fixation measurements.
See the [architecture guide](../docs/architecture.md) for the role of each model
component and how the profile changes the result.

## Gallery

The README illustrations use selected personalized predictions. See
[example details](../docs/model.md#illustrated-examples) for source images,
fixations and rendering. Saved user profiles are not included in the repository.
