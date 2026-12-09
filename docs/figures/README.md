# Architecture figures

The **functional diagram** is the main illustration used in the repository
README, [architecture guide](../architecture.md) and [model guide](../model.md).
It shows each component's purpose and the flow from image/history inputs to
personalized attention. ResNet50, DeepGaze and DINOv2 remain single components;
their internals belong in the [implementation reference](../architecture-implementation.md).

## Files and generators

Run the following commands from the repository root. Both generators use the
Python standard library and read the shared `figure-base.css`; generating the
figures does not load model weights or execute inference.

| Figure | Generator | HTML / SVG / PDF basename | PDF page size |
|---|---|---|---|
| Main functional diagram | `python tools/build_detailed_architecture_figure.py` | `salunblo-architecture-detailed` | 240 × 133 mm |
| Supplementary technical overview | `python tools/build_architecture_figure.py` | `salunblo-architecture` | 240 × 194 mm |

The `-detailed` filename is retained for existing links; its current content is
the simplified functional diagram. The main generator imports the viewer CSS
and JavaScript from `build_architecture_figure.py`, so both scripts are needed.
Keep these sources together in source releases.

The generators write self-contained HTML viewers and standalone SVGs into this
directory. They do not update PDFs automatically. Re-export a PDF after a visual
change so the checked-in HTML, SVG and PDF agree.

## Open and export

Open the main HTML viewer from a file browser or, on Windows:

```powershell
Start-Process .\docs\figures\salunblo-architecture-detailed.html
```

The toolbar provides zoom, guides and edit mode. In edit mode, double-click text
to change it, drag a block to move it, or use its resize handle. Connectors remain
in place when blocks move. Browser edits last only for that session unless
exported. Make lasting changes in the generator and regenerate the artifacts.

- **SVG:** use the generated `.svg`, or **Export SVG** to save browser edits.
- **PDF:** use **Save PDF**, choose **Save as PDF**, set margins to none, and
  disable browser headers/footers if shown. Keep the page dimensions above.
- **Markdown:** embed the SVG so text and geometry remain sharp when scaled;
  link the HTML separately for interactive inspection.

## Review after a change

Verify the component roles and prediction order against `api.py`, `_provider.py`
and `_composition.py`. In particular, personal corrections occur on both sides
of the 50/50 ResNet/DeepGaze mixture. The functional diagram groups these
operations into **Personalize & combine**.

Inspect the HTML at a normal viewing size and the exported PDF. Check that labels
fit inside their blocks, arrows connect the intended elements, and the PDF has
one page with selectable text and vector geometry. Review guides and editing
handles must not appear in the export. If the flow changes, update the captions
and component descriptions in the architecture guide.

## Distribution

`MANIFEST.in` includes these Markdown, HTML, SVG, PDF and CSS files in the source
distribution. `tools/export_source.py` includes them in the clean repository ZIP.
The generators are included with the other Python tools. Documentation figures
do not need to be installed in the inference wheel.

After changing figure files or export rules, a repository archive can be checked
without downloading models:

```sh
python tools/export_source.py --output output/salunblo-documentation-check.zip
```

Inspect the ZIP for this guide, both generators, the shared CSS, and the HTML,
SVG and PDF referenced by the documentation.
