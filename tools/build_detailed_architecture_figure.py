"""Build a functional architecture figure showing the role of each component."""

from html import escape
from pathlib import Path

from build_architecture_figure import VIEWER_CSS, VIEWER_JS

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "figures"
NAME = "salunblo-architecture-detailed"
W, H = 2400, 1330
INK = "#26332f"
PALETTE = {
    "green": ("#eaf1e2", "#738d5a", "#d2e2bf"),
    "orange": ("#fff0dd", "#b07a42", "#f6d5aa"),
    "purple": ("#f0e9f4", "#9171a1", "#decde8"),
    "blue": ("#e6eff6", "#607f99", "#c9dcea"),
    "teal": ("#e7f2ef", "#5c8e83", "#c7e1d9"),
    "gray": ("#f3f4f3", "#8a9490", "#e0e5e2"),
}


class ScientificFigure:
    def __init__(self):
        self.backgrounds, self.connections, self.elements, self.labels = [], [], [], []

    def text(
        self, x, y, text, size=22, bold=False, anchor="start", target=None, fill=INK
    ):
        target = self.labels if target is None else target
        target.append(
            f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{700 if bold else 400}" '
            f'text-anchor="{anchor}" fill="{fill}">{escape(text)}</text>'
        )

    def panel(self, x, y, w, h, title, theme, subtitle=None):
        bg, stroke, _ = PALETTE[theme]
        self.backgrounds.append(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="17" '
            f'fill="{bg}" stroke="{stroke}" stroke-width="2"/>'
        )
        self.text(x + 28, y + 42, title, 32, True)
        if subtitle:
            self.text(x + 28, y + 79, subtitle)

    def group(self, ident, x, y, w, h, items):
        self.elements.append(
            f'<g id="{ident}" data-node="true" data-editable="true" '
            f'data-width="{w}" data-height="{h}" data-x="{x}" data-y="{y}" '
            f'data-scale="1" transform="translate({x} {y})">' + "".join(items) + "</g>"
        )

    def node(self, ident, x, y, w, h, title, lines=(), theme="gray", personal=False):
        bg, stroke, deep = PALETTE[theme]
        items = [
            f'<rect width="{w}" height="{h}" rx="9" fill="{deep if personal else "#ffffff"}" '
            f'stroke="{stroke}" stroke-width="2"/>'
        ]
        self.text(w / 2, 36, title, 26, True, "middle", items)
        for i, line in enumerate(lines):
            self.text(w / 2, 68 + 27 * i, line, 22, False, "middle", items)
        self.group(ident, x, y, w, h, items)

    def path(self, d, theme="gray", dashed=False, arrow=True):
        stroke = PALETTE[theme][1]
        self.connections.append(
            f'<path d="{d}" fill="none" stroke="{stroke}" stroke-width="2.5" '
            'stroke-linecap="round" stroke-linejoin="round" '
            + ('stroke-dasharray="8 6" ' if dashed else "")
            + (f'marker-end="url(#arrow-{theme})"' if arrow else "")
            + "/>"
        )

    def svg(self, guides=False):
        markers = "".join(
            f'<marker id="arrow-{theme}" viewBox="0 0 10 10" refX="9" refY="5" '
            f'markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0 0L10 5L0 10Z" '
            f'fill="{values[1]}"/></marker>'
            for theme, values in PALETTE.items()
        )
        grid = "".join(f'<path d="M{x} 0V{H}"/>' for x in range(0, W, 100))
        grid += "".join(f'<path d="M0 {y}H{W}"/>' for y in range(0, H, 100))
        return (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="240mm" height="133mm" viewBox="0 0 {W} {H}" '
            'class="figure-canvas" font-family="Arial, Helvetica, sans-serif" role="img" aria-labelledby="title desc">'
            '<title id="title">Salunblo functional architecture</title>'
            '<desc id="desc">A new image is processed by ResNet50, DeepGaze, DINOv2 and detail descriptors. '
            "A reusable user profile provides personal preferences and memory. The signals are "
            "personalized and combined into a normalized attention map.</desc>"
            f'<defs>{markers}</defs><rect width="{W}" height="{H}" fill="white"/>'
            '<g id="panel-frames">'
            + "".join(self.backgrounds)
            + '</g><g id="panel-assets"/>'
            '<g id="annotation-geometry">' + "".join(self.connections) + "</g>"
            '<g id="creation-elements">' + "".join(self.elements) + "</g>"
            '<g id="annotation-text" data-editable="true">'
            + "".join(self.labels)
            + "</g>"
            + (
                f'<g id="review-guides" data-review-only="true" fill="none" stroke="#607f99" stroke-opacity="0.18">{grid}</g>'
                if guides
                else ""
            )
            + "</svg>"
        )


def build():
    f = ScientificFigure()
    f.text(
        1200,
        60,
        "SALUNBLO · HOW PERSONALIZED ATTENTION IS PREDICTED",
        32,
        True,
        "middle",
    )
    f.panel(40, 100, 2320, 170, "INPUTS", "blue")
    f.node(
        "query-image",
        90,
        155,
        510,
        90,
        "New image",
        ["Predict attention without new eye-tracking data"],
        "blue",
    )
    f.node(
        "calibration-history",
        1060,
        155,
        1250,
        90,
        "Calibration: ≥8 images + eye fixations from one person",
        ["Used to create a reusable profile; not supplied again for each prediction"],
        "blue",
    )

    f.panel(
        40,
        330,
        1470,
        470,
        "IMAGE SIGNALS",
        "green",
        "What each component contributes to the prediction.",
    )
    f.node(
        "resnet",
        90,
        450,
        320,
        120,
        "Our ResNet50",
        ["Learned base prediction", "of visual attention"],
        "green",
    )
    f.node(
        "deepgaze",
        450,
        450,
        320,
        120,
        "DeepGaze",
        ["A complementary", "attention prediction"],
        "teal",
    )
    f.node(
        "dino",
        810,
        450,
        320,
        120,
        "DINOv2",
        ["Describe visual content", "to find similar regions"],
        "orange",
    )
    f.node(
        "image-details",
        1170,
        450,
        320,
        120,
        "Image details",
        ["Edges, color and contrast", "for fine corrections"],
        "gray",
    )
    f.path("M345 245V300H55V420H1330", "blue", arrow=False)
    for x in (250, 610, 970, 1330):
        f.path(f"M{x} 420V450", "blue")
    f.node(
        "content-memory",
        790,
        650,
        360,
        110,
        "Personal content memory",
        ["Match similar image regions", "to this person's preferences"],
        "orange",
        personal=True,
    )
    f.path("M970 570V650", "orange")

    f.panel(
        1570,
        330,
        790,
        470,
        "REUSABLE USER PROFILE",
        "orange",
        "Calibrate once; reuse on new images.",
    )
    f.node(
        "personal-profile",
        1620,
        450,
        690,
        130,
        "Learn the person's viewing preferences",
        [
            "Spatial habits · content preferences · detail sensitivity",
            "Shared neural networks remain frozen",
        ],
        "orange",
        personal=True,
    )
    f.path("M1685 245V300H1965V330", "orange")
    f.text(1620, 645, "Short history → fit personal corrections", 26)
    f.text(1620, 690, "Extended history → remember attended content", 26)
    f.text(1620, 735, "Full history → adapt spatial attention", 26)

    f.path("M250 570V880", "green")
    f.path("M610 570V880", "teal")
    f.path("M970 760V880", "orange")
    f.path("M1330 570V880", "gray")
    f.path("M1620 515H1535V705H1342Q1330 689 1318 705H1150", "orange", dashed=True)
    f.path("M2310 515H2335V880", "orange", dashed=True)

    f.panel(
        40,
        880,
        2320,
        380,
        "PERSONALIZE & COMBINE",
        "purple",
        "Image signals and the saved profile jointly determine the final prediction.",
    )
    f.node(
        "personalized-composition",
        90,
        1000,
        1550,
        160,
        "Adjust the predictions to the person",
        [
            "Adapt the ResNet and DeepGaze attention maps, then combine them 50/50.",
            "Transfer preferences through memory and refine the result with image-detail cues.",
            "Normalize the final distribution over image pixels.",
        ],
        "purple",
        personal=True,
    )
    f.node(
        "attention-output",
        1760,
        1000,
        540,
        160,
        "Personalized attention map",
        [
            "Same height and width as the input image",
            "Probability over pixels · sum = 1",
            "Where this person is likely to look",
        ],
        "purple",
    )
    f.path("M1640 1080H1760", "purple")
    f.text(
        90,
        1210,
        "Without a profile: population prediction from ResNet + DeepGaze, with personal corrections disabled.",
        22,
    )
    f.text(1760, 1205, "Optional: attention-based selective blur.", 22)
    f.text(
        65,
        1308,
        "Solid arrows: image information. Dashed arrows: saved personal state. Known models are shown as complete components.",
        22,
    )
    return f


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    figure = build()
    (OUT / f"{NAME}.svg").write_text(figure.svg(), encoding="utf-8")
    css = (OUT / "figure-base.css").read_text(encoding="utf-8")
    viewer_css = VIEWER_CSS.replace("194mm", "133mm")
    js = VIEWER_JS.replace("salunblo-architecture.svg", f"{NAME}.svg")
    page = f'''<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Salunblo | Functional architecture</title>
<style>{css}\n{viewer_css}</style></head><body class="guides-hidden"><div class="app-shell">
<header class="review-toolbar"><div class="review-meta"><strong>Salunblo · Functional architecture</strong>
Image signals · personal preferences · attention prediction</div><nav class="review-controls" aria-label="Figure controls">
<button id="zoom-out" aria-label="Zoom out">−</button><button id="zoom-in" aria-label="Zoom in">+</button>
<button id="fit">Fit <span id="zoom-label">100%</span></button><button id="guides" aria-pressed="false">Guides</button>
<button id="edit" aria-pressed="false">Edit</button><button id="export">Export SVG</button><button id="print">Save PDF</button>
</nav></header><main class="figure-stage"><div class="figure-viewport">{figure.svg(True)}</div></main>
<footer class="viewer-note"><p><strong>Read from inputs to the attention map.</strong> Each block explains what a component contributes.
The saved user profile supplies the personal preferences used by memory and the final composition.</p>
<p>Use + to zoom. Edit enables text changes, card dragging and scaling; connectors stay in place.
SVG export preserves browser edits. PDF uses a 240 × 133 mm vector page. <a href="salunblo-architecture.html">Technical overview</a> ·
<a href="../architecture.md">Architecture documentation</a> · <a href="{NAME}.svg">SVG</a> · <a href="{NAME}.pdf">PDF</a></p>
</footer></div><script>{js}</script></body></html>'''
    (OUT / f"{NAME}.html").write_text(page, encoding="utf-8")
    print(f"Created {NAME}.svg and .html")


if __name__ == "__main__":
    main()
