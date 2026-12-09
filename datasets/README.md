# Source data

Use the environment from the [training setup](../docs/training.md#set-up-and-prepare-data).
Datasets are downloaded separately and are not included in the package.

```powershell
.\.venv-training\Scripts\python.exe .\datasets\download.py
.\.venv-training\Scripts\python.exe .\datasets\download.py --download
.\.venv-training\Scripts\python.exe .\datasets\prepare.py --raw .\datasets\raw --output .\datasets\prepared\v1
```

`download.py` without `--download` only prints the inventory. UEyes uses selective
HTTP ZIP extraction for images, raw eye-tracker logs and metadata. Other sources
use their public releases. Downloads have recorded hashes; pinned checksums are
enforced where available. Extracted files are checked against ZIP size/CRC.
Changing a source does not silently overwrite an existing verified download.

Source pages/releases:

- UEyes: <https://zenodo.org/records/8010312>, all four categories including posters.
- Mobile UI: <https://userinterfaces.aalto.fi/mobile-saliency/>.
- WebSaliency: <http://vision.cs.stonybrook.edu/~soura/websaliency.html>; original
  train/test JSON and image stimuli.
- FiWi: author webpage dataset archive; URL and SHA256 are pinned in `download.py`.
- AdSERP: <https://zenodo.org/records/15236546>; fixation data, screenshots and task XML.

Existing raw files can be reused, for example:

```powershell
.\.venv-training\Scripts\python.exe .\datasets\prepare.py --raw ..\data\raw --source-path adserp=..\data\ui_expansion\raw\adserp --output .\datasets\prepared\v1
```

Use `--source-path name=directory` repeatedly to override individual dataset locations. Interrupted preparation can be resumed
with identical arguments plus `--resume`. Completed prepared directories are immutable.

Outputs: `images.jsonl`, `observations.jsonl`, `histories.json`, `history_audit.json`,
`audit.json`, and canonical RGB images. `audit.json` is written only after passing
the split/history checks. Training checks its manifest hashes before work starts.

The preparation freezes:

| Source | Shared-weight training / validation | Final evaluation and history |
|---|---|---|
| UEyes | Official Train; reserve approximately 10% by global screen group and person/category balance if no official validation exists | Exactly the release Test image membership; same-person/same-category training history |
| Mobile UI | 70% train / 10% validation of all screens; grouped by app/content, balanced by manufacturer and participant coverage | 20% test; training history |
| WebSaliency | Official Train with internal validation if none supplied; pooled fixation targets, no fabricated people | Official Test; dataset-level training history for the composition |
| FiWi | None | 10 representative screens/person for calibration; remaining groups queried |
| AdSERP | None | Up to 20 representative screens/person; leave at least one query group; same search task variants excluded from queries |

All observations of a screen share the same internal image split. Duplicates
and conservative near-duplicate candidates are grouped. A training screen related
to an official test screen is quarantined, not added to the official test.
Actual fractions, missing annotations, exclusions and history sizes must be read
from the generated audit; group constraints can prevent exact percentages.

Coordinates: UEyes reconstructs the display canvas and first 7 seconds from raw
logs; Mobile UI uses the documented presentation crop and left-eye events in the
first 3.5 seconds; WebSaliency converts the original JSON one-based
coordinates minus one; FiWi reproduces MATLAB rounding/display size and checks
every supplied binary fixation map; AdSERP uses the first 3 seconds from the first
recorded fixation in document coordinates. These temporal protocols differ.

WebSaliency observations are pooled per image because persistent subject identity
is unavailable. Source calibration also pools raw fixation points per image:
observers with more points contribute more mass. This differs from equally
weighting each observer's normalized map and is explicitly recorded in the bundle.

UEyes targets are reconstructed from raw logs while preserving official split
membership.
