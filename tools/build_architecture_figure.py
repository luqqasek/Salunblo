"""Generate the Salunblo architecture diagram using the Python standard library."""

from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "figures"
WIDTH, HEIGHT = 2400, 1940
COLORS = {
    "ink": "#233247",
    "muted": "#52657a",
    "line": "#d8e2eb",
    "blue": "#2667c9",
    "teal": "#087f8c",
    "purple": "#7850b5",
    "amber": "#ad6a12",
    "slate": "#53677f",
}
FILL = {
    "blue": "#edf4ff",
    "teal": "#eaf7f7",
    "purple": "#f3effa",
    "amber": "#fff6e8",
    "slate": "#f3f6fa",
}


class Figure:
    def __init__(self):
        self.frames, self.nodes, self.edges, self.labels = [], [], [], []

    def text(self, x, y, value, size=21, bold=False, color="ink", target=None):
        target = self.labels if target is None else target
        target.append(
            f'<text x="{x}" y="{y}" font-size="{size}" '
            f'font-weight="{700 if bold else 400}" fill="{COLORS.get(color, color)}">'
            f"{escape(value)}</text>"
        )

    def panel(self, x, y, w, h, title, subtitle):
        self.frames.append(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" '
            'rx="18" fill="#ffffff" stroke="#d8e2eb" stroke-width="2"/>'
        )
        self.text(x + 30, y + 42, title, 28, True)
        if subtitle:
            self.text(x + 30, y + 77, subtitle, color="muted")

    def node(self, ident, x, y, w, h, title, lines, color="slate", note=""):
        items = [
            f'<g id="{ident}" data-editable="true" data-node="true" '
            f'data-x="{x}" data-y="{y}" data-scale="1" transform="translate({x} {y})">',
            f"<title>{escape(note or title)}</title>",
            f'<rect width="{w}" height="{h}" rx="12" fill="{FILL[color]}" '
            f'stroke="{COLORS[color]}" stroke-width="2"/>',
            f'<rect x="0" y="17" width="5" height="{h - 34}" rx="2" fill="{COLORS[color]}"/>',
        ]
        self.text(22, 38, title, 25, True, target=items)
        for index, line in enumerate(lines):
            if line:
                self.text(22, 70 + 26 * index, line, target=items)
        items.append("</g>")
        self.nodes.extend(items)

    def arrow(self, path, color="slate", dashed=False, end=True):
        self.edges.append(
            f'<path d="{path}" fill="none" stroke="{COLORS[color]}" '
            'stroke-width="2.5" stroke-linejoin="round" '
            + ('stroke-dasharray="8 7" ' if dashed else "")
            + (f'marker-end="url(#arrow-{color})" ' if end else "")
            + "/>"
        )

    def svg(self, guides=False):
        markers = "".join(
            f'<marker id="arrow-{name}" viewBox="0 0 10 10" refX="9" refY="5" '
            f'markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
            f'<path d="M0 0L10 5L0 10Z" fill="{COLORS[name]}"/></marker>'
            for name in ("slate", "blue", "teal", "purple", "amber")
        )
        grid = "".join(f'<path d="M{x} 0V{HEIGHT}"/>' for x in range(0, WIDTH, 100))
        grid += "".join(f'<path d="M0 {y}H{WIDTH}"/>' for y in range(0, HEIGHT, 100))
        return (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="240mm" height="194mm" '
            f'viewBox="0 0 {WIDTH} {HEIGHT}" class="figure-canvas" role="img" '
            'aria-labelledby="figure-title figure-desc" font-family="Arial, Helvetica, sans-serif">'
            '<title id="figure-title">Salunblo system architecture</title>'
            '<desc id="figure-desc">Three nested personal histories build a reusable profile. '
            "A new image is processed by ResNet50, DINOv2, DeepGaze MSDB and visual descriptors. "
            "Personalized ResNet and DeepGaze densities are mixed equally, then detail and "
            "gated memory corrections are applied before spatial normalization.</desc>"
            f'<defs>{markers}</defs><rect width="{WIDTH}" height="{HEIGHT}" fill="white"/>'
            '<g id="panel-frames">' + "".join(self.frames) + "</g>"
            '<g id="panel-assets"/>'
            '<g id="annotation-geometry">' + "".join(self.edges) + "</g>"
            '<g id="creation-elements">' + "".join(self.nodes) + "</g>"
            '<g id="annotation-text" data-editable="true">'
            + "".join(self.labels)
            + "</g>"
            + (
                f'<g id="review-guides" data-review-only="true" fill="none" stroke="#2667c9" '
                f'stroke-opacity="0.16" stroke-width="1">{grid}</g>'
                if guides
                else ""
            )
            + "</svg>"
        )


def build_figure():
    f = Figure()
    f.text(70, 61, "SALUNBLO  /  FROM PERSONAL HISTORY TO VISUAL ATTENTION", 28, True)
    f.text(
        70,
        102,
        "A reusable user profile steers shared, frozen image models on a new image.",
        25,
        color="muted",
    )
    f.text(1985, 65, "SYSTEM ARCHITECTURE", 21, True, "blue")
    f.text(1985, 98, "Code-backed · vector figure", color="muted")

    f.panel(
        40,
        145,
        2320,
        365,
        "A / BUILD THE USER PROFILE ONCE",
        "The same person's history is shuffled deterministically; the subsets below are nested, not separate datasets.",
    )
    f.node(
        "history-input",
        70,
        260,
        300,
        160,
        "Personal history",
        ["N ≥ 8 distinct images", "+ pixel fixations [x, y]", "One person"],
        "amber",
    )
    f.node(
        "short-history",
        440,
        260,
        400,
        160,
        "Short · min(N, 20)",
        [
            "Geometry, semantics, details",
            "DeepGaze calibration + prior",
            "Extra memory + reliability",
        ],
        "amber",
    )
    f.node(
        "extended-history",
        900,
        260,
        400,
        160,
        "Extended · min(N, 80)",
        [
            "256-D DINOv2 feature keys",
            "Observed / expected attention",
            "Transfer local preferences",
        ],
        "purple",
    )
    f.node(
        "full-history",
        1360,
        260,
        400,
        160,
        "Full · all N images",
        [
            "D100 local adaptation",
            "Scale weights, gain, smoothing",
            "Personal spatial KDE prior",
        ],
        "blue",
    )
    f.node(
        "saved-profile",
        1830,
        260,
        500,
        160,
        "Saved UserProfile",
        [
            "Parameters + priors + feature memories",
            "Reused without fitting at prediction time",
            "Bound to the exact model-weight bundle",
        ],
        "amber",
    )
    f.arrow("M370 340H405V240H1560", "amber", end=False)
    for x in (640, 1100, 1560):
        f.arrow(f"M{x} 240V260", "amber")
        f.arrow(f"M{x} 420V450", "amber", end=False)
    f.arrow("M640 450H2080V420", "amber")
    f.text(
        70,
        486,
        "History images use the shared feature extractors below; only personal state is fitted during calibration.",
        color="muted",
    )

    f.panel(
        40,
        550,
        2320,
        940,
        "B / PREDICT ON A NEW IMAGE",
        "Input: a new RGB image and, optionally, the saved profile. No query-image fixations are needed.",
    )
    f.frames.append(
        '<rect x="990" y="650" width="540" height="810" rx="16" fill="#fffcf6" stroke="#dfbf8c" stroke-width="1.5" stroke-dasharray="7 6"/>'
    )
    f.text(70, 686, "INPUT", 21, True, "muted")
    f.text(470, 686, "SHARED IMAGE COMPUTATION", 21, True, "muted")
    f.text(1010, 686, "PERSONAL STATE + QUERY FEATURES", 21, True, "amber")
    f.text(1620, 686, "COMPOSITION", 21, True, "muted")
    f.text(2020, 686, "OUTPUT", 21, True, "muted")
    f.arrow("M2210 420V530H1260V650", "amber", dashed=True)
    f.text(1340, 566, "Dashed amber: saved profile", color="amber")

    f.node(
        "query-image",
        70,
        955,
        300,
        160,
        "New RGB image",
        ["H × W × 3", "Path or PIL image", "Not a calibration image"],
        "slate",
    )
    f.node(
        "resnet",
        470,
        720,
        470,
        140,
        "Project-trained ResNet50",
        [
            "Multiscale image features + coordinates",
            "3586 → 64 channels at 48 × 48",
            "Learned population readout",
        ],
        "blue",
    )
    f.node(
        "dino-semantic",
        470,
        910,
        470,
        140,
        "DINOv2 ViT-B/14 + PCA",
        [
            "392 × 392 input · patch size 14",
            "768-D patch features → 256-D PCA",
            "24 × 24 image-aligned feature grid",
        ],
        "purple",
    )
    f.node(
        "deepgaze",
        470,
        1100,
        470,
        140,
        "DeepGaze MSDB",
        [
            "CLIP RN50x64 + DINOv2 ViT-B/14",
            "Image features + center-bias prior",
            "Complementary attention density",
        ],
        "teal",
    )
    f.node(
        "descriptors",
        470,
        1290,
        470,
        140,
        "Visual-detail descriptors",
        [
            "16 handcrafted image maps",
            "Intensity, color, edges, local contrast",
            "Spatial interactions → 64 × 96 × 96",
        ],
        "slate",
    )
    f.arrow("M370 1035H415", end=False)
    f.arrow("M415 790V1360", end=False)
    for y in (790, 980, 1170, 1360):
        f.arrow(f"M415 {y}H470")
    f.text(70, 1175, "Shared network weights", color="muted")
    f.text(70, 1204, "stay frozen at inference", color="muted")
    f.text(70, 1233, "and during user calibration.", color="muted")

    f.node(
        "local-attention",
        1010,
        720,
        500,
        140,
        "Personalized local attention",
        [
            "D100 scale mixture + gain + KDE prior",
            "Geometry + semantic / memory residuals",
            "Normalize to a spatial density",
        ],
        "blue",
    )
    f.node(
        "semantic-memory",
        1010,
        910,
        500,
        140,
        "Semantic coefficients + memories",
        [
            "64 semantic coefficients from short history",
            "256-D extended memory → local correction",
            "64-D out-of-fold memory → extra correction",
        ],
        "purple",
    )
    f.node(
        "deep-calibration",
        1010,
        1100,
        500,
        140,
        "Personalized DeepGaze",
        [
            "9 parameters: geometry, gain, blur, prior",
            "Short-history spatial preference prior",
            "Normalize to a spatial density",
        ],
        "teal",
    )
    f.node(
        "detail-correction",
        1010,
        1290,
        500,
        140,
        "Personalized detail residual",
        [
            "Short-history fit of 64 coefficients",
            "½ × weighted descriptor sum",
            "Resize to the query image",
        ],
        "slate",
    )
    for y, color in ((790, "blue"), (980, "purple"), (1170, "teal"), (1360, "slate")):
        f.arrow(f"M940 {y}H1010", color)
    f.arrow("M1460 910V860", "purple")
    f.text(1030, 891, "semantic + ½ extended-memory correction", color="purple")

    f.node(
        "density-mixture",
        1620,
        740,
        300,
        155,
        "Mix densities",
        ["50% local attention", "+ 50% DeepGaze", "In probability space"],
        "blue",
    )
    f.arrow("M1510 790H1620", "blue")
    f.arrow("M1510 1170H1555V855H1620", "teal")
    f.node(
        "log-corrections",
        1620,
        1100,
        300,
        175,
        "Add corrections",
        ["Detail residual", "+ ½ × gate × extra", "Added in log space"],
        "purple",
    )
    f.arrow("M1770 895V1100", "blue")
    f.text(1790, 1018, "log", color="blue")
    # A bridge at the single crossing distinguishes independent signals.
    f.arrow("M1510 1010H1543Q1555 990 1567 1010H1680V1100", "purple")
    f.text(1580, 1065, "extra", color="purple")
    f.arrow("M1510 1360H1770V1275", "slate")
    f.text(1574, 1405, "detail", color="muted")

    f.node(
        "population-fallback",
        2020,
        720,
        310,
        290,
        "Without a profile",
        [
            "ResNet at reference 384 px",
            "+ uncalibrated DeepGaze",
            "Equal 50/50 density mixture",
            "",
            "No personal corrections",
            "Same output contract",
        ],
        "slate",
    )
    f.node(
        "attention-output",
        2020,
        1100,
        310,
        175,
        "Attention density",
        [
            "Spatial normalization",
            "float32 · H × W · Σp = 1",
            "Original image dimensions",
        ],
        "teal",
    )
    f.arrow("M1920 1187H2020", "purple")
    f.arrow("M2175 1010V1100")
    f.node(
        "optional-blur",
        2020,
        1310,
        310,
        120,
        "Optional selective blur",
        ["Top-attention area mask", "Sharp regions + blurred rest"],
        "slate",
    )
    f.arrow("M2175 1275V1310", "teal")
    f.text(
        70,
        1469,
        "DINOv2 is shared by DeepGaze and the semantic branch. Feature preprocessing differs; intermediate tensors are not assumed to be shared.",
        color="muted",
    )

    f.panel(40, 1520, 2320, 355, "C / KEY COMPUTATIONS", "")
    f.node(
        "resnet-detail",
        70,
        1590,
        760,
        250,
        "ResNet readout",
        [
            "layer2 / layer3 / layer4: 512 + 1024 + 2048 channels",
            "+ (x, y) coordinates → 3586 × 48 × 48 → 1×1 Conv → 64",
            "Scale mixture → GN / GELU / 3×3 Conv / GN / GELU",
            "↑ 96² → 3×3 Conv / GN / GELU → 1×1 Conv → ↑ 192²",
            "Remove letterbox padding → working grid / original size",
        ],
        "blue",
    )
    f.node(
        "semantic-detail",
        870,
        1590,
        710,
        250,
        "Semantic profile and kernel memory",
        [
            "64 standardized PCA channels + 25 spatial maps = 89",
            "Mean history moment → MLP 89 → 64 → 89 (GELU)",
            "First 64 outputs × bounded tanh → semantic coefficients",
            "Kernel: feature similarity → observed / expected ratio",
            "Log-ratio clipped to [−2, 2]; extra-memory gate ∈ [0, 1]",
        ],
        "purple",
    )
    f.node(
        "final-detail",
        1620,
        1590,
        710,
        250,
        "Final prediction",
        [
            "m = 0.5 × p(local, user) + 0.5 × p(DeepGaze, user)",
            "p = spatial softmax[ log(m) + detail + 0.5 × gate × extra ]",
            "All corrections are aligned to the output image size.",
            "Attention is a spatial density, not a temporal scanpath.",
            "Blur selects image area, not attention probability mass.",
        ],
        "teal",
    )
    f.text(
        70,
        1915,
        "Source: api.py · _networks.py · _provider.py · _composition.py · _math.py · _deepgaze.py",
        color="muted",
    )
    f.text(1910, 1915, "Salunblo / composition156", color="muted")
    return f


VIEWER_CSS = r"""
:root { --fig-bg:#edf2f7; --fig-ink:#233247; --fig-muted:#52657a;
  --fig-line:#d8e2eb; --fig-accent:#2667c9; --fig-shadow:none; }
body { padding:24px; }
.app-shell { max-width:1920px; margin:auto; }
.review-toolbar { position:sticky; top:0; z-index:5; background:#edf2f7;
  padding:12px 0; border-bottom:1px solid #d8e2eb; }
.review-meta strong { display:block; font-size:20px; color:#233247; margin-bottom:6px; }
.review-controls button:focus-visible { outline:3px solid #2667c9; }
.figure-viewport { display:block; padding:0; min-height:0; border-radius:12px; }
.figure-canvas { display:block; width:100%; max-width:none; height:auto; }
.viewer-note { font:14px/1.6 Arial,sans-serif; color:#52657a; max-width:1100px; }
.viewer-note a { color:#2667c9; }
.figure-canvas text { user-select:text; }
.edit-mode .figure-canvas { touch-action:none; }
.edit-mode [data-node] { cursor:move; }
.edit-mode text { cursor:text; }
.fig-selected { outline:none!important; }
.fig-selected > rect:first-of-type { stroke-width:4; }
@page { margin:0; size:240mm 194mm; }
@media print {
  html,body { margin:0!important; padding:0!important; width:240mm; height:194mm; }
  .app-shell { display:block; max-width:none; margin:0; }
  .review-toolbar,.viewer-note { display:none!important; }
  .figure-stage,.figure-viewport { overflow:visible!important; border:0; padding:0; }
  .figure-canvas { width:240mm!important; height:194mm!important; }
  .fig-selected { display:inline!important; outline:none!important; }
  .fig-selected > rect:first-of-type { stroke-width:2; }
  * { print-color-adjust:exact; -webkit-print-color-adjust:exact; }
}
"""

VIEWER_JS = r"""
const canvas=document.querySelector('.figure-canvas');
let zoom=1, selected=null, drag=null;
function setZoom(value){zoom=Math.max(.35,Math.min(4,value));canvas.style.width=(zoom*100)+'%';document.getElementById('zoom-label').textContent=Math.round(zoom*100)+'%';}
function point(event){return new DOMPoint(event.clientX,event.clientY).matrixTransform(canvas.getScreenCTM().inverse());}
function clearSelection(){if(selected)selected.classList.remove('fig-selected');selected=null;canvas.querySelectorAll('.fig-resize-handle').forEach(x=>x.remove());}
function updateNode(){selected.setAttribute('transform',`translate(${selected.dataset.x} ${selected.dataset.y}) scale(${selected.dataset.scale})`);updateHandle();}
function updateHandle(){canvas.querySelectorAll('.fig-resize-handle').forEach(x=>x.remove());if(!selected)return;
 const b=selected.getBBox(),s=+selected.dataset.scale,h=document.createElementNS(canvas.namespaceURI,'rect');
 h.setAttribute('x',+selected.dataset.x+(b.x+b.width)*s-9);h.setAttribute('y',+selected.dataset.y+(b.y+b.height)*s-9);
 h.setAttribute('width',18);h.setAttribute('height',18);h.setAttribute('class','fig-resize-handle');h.setAttribute('data-review-only','true');canvas.append(h);}
document.getElementById('zoom-in').onclick=()=>setZoom(zoom*1.25);
document.getElementById('zoom-out').onclick=()=>setZoom(zoom/1.25);
document.getElementById('fit').onclick=()=>setZoom(1);
document.getElementById('guides').onclick=function(){document.body.classList.toggle('guides-hidden');this.setAttribute('aria-pressed',!document.body.classList.contains('guides-hidden'));};
document.getElementById('edit').onclick=function(){document.body.classList.toggle('edit-mode');this.setAttribute('aria-pressed',document.body.classList.contains('edit-mode'));this.classList.toggle('active');clearSelection();};
document.getElementById('print').onclick=()=>window.print();
document.getElementById('export').onclick=()=>{
 const svg=canvas.cloneNode(true);svg.querySelectorAll('[data-review-only],.fig-resize-handle').forEach(x=>x.remove());
 svg.querySelectorAll('.fig-selected').forEach(x=>x.classList.remove('fig-selected'));
 svg.removeAttribute('style');svg.removeAttribute('class');
 const url=URL.createObjectURL(new Blob([new XMLSerializer().serializeToString(svg)],{type:'image/svg+xml;charset=utf-8'}));
 const a=document.createElement('a');a.href=url;a.download='salunblo-architecture.svg';a.click();setTimeout(()=>URL.revokeObjectURL(url),2000);
};
canvas.addEventListener('dblclick',e=>{if(!document.body.classList.contains('edit-mode'))return;const t=e.target.closest('text');if(!t)return;e.preventDefault();const value=prompt('Edit diagram text:',t.textContent);if(value!==null)t.textContent=value;updateHandle();});
canvas.addEventListener('pointerdown',e=>{
 if(!document.body.classList.contains('edit-mode')||e.button!==0)return;
 const resize=e.target.classList.contains('fig-resize-handle');
 if(!resize){const node=e.target.closest('[data-node]');clearSelection();if(!node)return;selected=node;node.classList.add('fig-selected');updateHandle();}
 if(!selected)return;const p=point(e);drag={resize,start:p,x:+selected.dataset.x,y:+selected.dataset.y,scale:+selected.dataset.scale,width:selected.getBBox().width};
 canvas.setPointerCapture(e.pointerId);e.preventDefault();
});
canvas.addEventListener('pointermove',e=>{if(!drag||!selected)return;const p=point(e);
 if(drag.resize)selected.dataset.scale=Math.max(.5,Math.min(2.5,drag.scale+(p.x-drag.start.x)/drag.width));
 else {selected.dataset.x=drag.x+p.x-drag.start.x;selected.dataset.y=drag.y+p.y-drag.start.y;}
 updateNode();});
canvas.addEventListener('pointerup',()=>drag=null);canvas.addEventListener('pointercancel',()=>drag=null);
document.addEventListener('keydown',e=>{if(e.key==='Escape'){drag=null;clearSelection();}});
"""


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    base = (OUT / "figure-base.css").read_text(encoding="utf-8")
    figure = build_figure()
    (OUT / "salunblo-architecture.svg").write_text(figure.svg(), encoding="utf-8")
    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Salunblo | System architecture</title><style>{base}\n{VIEWER_CSS}</style></head>
<body class="guides-hidden"><div class="app-shell">
<header class="review-toolbar"><div class="review-meta"><strong>Salunblo · System architecture</strong>
History → reusable profile → attention on a new image</div><nav class="review-controls" aria-label="Figure controls">
<button id="zoom-out" aria-label="Zoom out">−</button><button id="zoom-in" aria-label="Zoom in">+</button>
<button id="fit">Fit <span id="zoom-label">100%</span></button><button id="guides" aria-pressed="false">Guides</button>
<button id="edit" aria-pressed="false">Edit</button><button id="export">Export SVG</button><button id="print">Save PDF</button>
</nav></header><main class="figure-stage"><div class="figure-viewport">{figure.svg(guides=True)}</div></main>
<footer class="viewer-note"><p><strong>Read A → B → C.</strong> A explains how the three histories build a profile.
B follows a new image through the system. C expands the key layers and the final composition.
The upper-right population route applies when no profile is supplied.</p>
<p>Enable Edit to move or scale cards and double-click text to change labels. Export SVG to preserve edits.
Connectors stay in place when cards move. For a vector PDF, choose Save as PDF with no margins and headers/footers disabled.
The page is 240 × 194 mm. <a href="../architecture.md">Architecture documentation</a> ·
<a href="salunblo-architecture.svg">Standalone SVG</a> · <a href="salunblo-architecture.pdf">Vector PDF</a></p></footer>
</div><script>{VIEWER_JS}</script></body></html>"""
    (OUT / "salunblo-architecture.html").write_text(page, encoding="utf-8")
    print("Wrote docs/figures/salunblo-architecture.html and .svg")


if __name__ == "__main__":
    main()
