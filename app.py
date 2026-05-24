from __future__ import annotations

import math

import numpy as np
import streamlit as st
from PIL import Image, ImageDraw, ImageFilter


CASES = {
    "CXR-0148": {
        "dataset": "Chest X-ray",
        "modality": "Frontal chest X-ray",
        "variant": 1,
        "metrics": ("0.884", "0.612", "0.741"),
        "findings": [
            ("Cardiomegaly", 0.82, "high", "cardiac silhouette"),
            ("Edema", 0.64, "medium", "lower lung fields"),
            ("Pleural Effusion", 0.38, "low", "costophrenic angles"),
            ("Atelectasis", 0.24, "low", "left base"),
        ],
        "notes": [
            "Activation is strongest around the enlarged cardiac silhouette.",
            "Secondary attention appears in the lower lung zones.",
            "No text marker dominance detected in this preview.",
        ],
    },
    "DERM-2210": {
        "dataset": "Skin lesion",
        "modality": "Dermoscopic lesion image",
        "variant": 0,
        "metrics": ("0.921", "0.784", "0.806"),
        "findings": [
            ("Melanoma", 0.71, "high", "asymmetric pigment edge"),
            ("Nevus", 0.23, "low", "central pigment network"),
            ("Seborrheic Keratosis", 0.18, "low", "surface texture"),
            ("Benign Keratosis", 0.12, "low", "outer border"),
        ],
        "notes": [
            "Activation follows the irregular border and darker pigment islands.",
            "Attention is not concentrated on peripheral ruler marks.",
            "Border asymmetry is driving the current top prediction.",
        ],
    },
    "CXR-0192": {
        "dataset": "Chest X-ray",
        "modality": "Portable chest X-ray",
        "variant": 0,
        "metrics": ("0.871", "0.584", "0.702"),
        "findings": [
            ("Edema", 0.31, "low", "perihilar region"),
            ("Pleural Effusion", 0.21, "low", "lower pleura"),
            ("Cardiomegaly", 0.18, "low", "cardiac border"),
            ("Consolidation", 0.09, "low", "right mid lung"),
        ],
        "notes": [
            "Low confidence distribution with diffuse attention.",
            "Review image quality before accepting a negative screen.",
            "Portable positioning may reduce calibration reliability.",
        ],
    },
}


st.set_page_config(page_title="MedLens Studio", layout="wide", initial_sidebar_state="expanded")
st.markdown(
    """
    <style>
    :root { --ink:#101820; --muted:#667085; --line:#d9e1e7; --teal:#0f766e; --red:#b42318; --amber:#b7791f; }
    .stApp { background:#eaf0f4; color:var(--ink); }
    [data-testid="stSidebar"] { background:#f8fafc; border-right:1px solid var(--line); }
    h1,h2,h3,p,span,label { letter-spacing:0; }
    [data-testid="stWidgetLabel"] p, .stRadio label, .stRadio label *, .stSlider p, .stSelectbox p { color:#334155 !important; font-weight:700; }
    [data-testid="stFileUploaderDropzone"] { background:#fff !important; border:1px solid var(--line) !important; border-radius:8px !important; }
    [data-testid="stFileUploaderDropzone"] * { color:#334155 !important; }
    [data-testid="stFileUploaderDropzone"] button,
    [data-testid="stFileUploaderDropzone"] button *,
    [data-testid="stFileUploaderDropzone"] [role="button"],
    [data-testid="stFileUploaderDropzone"] [role="button"] * { color:#ffffff !important; }
    header button,
    header button *,
    [data-testid="stBaseButton-header"],
    [data-testid="stBaseButton-header"] *,
    [data-testid="stMainMenuButton"],
    [data-testid="stMainMenuButton"] * { color:#ffffff !important; }
    [data-testid="stMainMenuButton"] svg { color:#ffffff !important; fill:currentColor !important; }
    [data-testid="stMainMenuButton"] svg path[fill="none"] { fill:none !important; }
    [data-testid="stMainMenuButton"] svg path:not([fill="none"]) { fill:#ffffff !important; }
    .brand { display:flex; align-items:center; gap:12px; margin:8px 0 22px; }
    .mark { width:44px; height:44px; border-radius:8px; background:var(--teal); color:white; display:grid; place-items:center; font-weight:900; }
    .brand-title { margin:0; font-size:18px; font-weight:900; color:#2563eb; }
    .brand-sub { margin:2px 0 0; color:var(--muted); font-size:12px; text-transform:uppercase; }
    .topbar { display:flex; justify-content:space-between; align-items:center; gap:16px; margin-bottom:14px; }
    .eyebrow { margin:0 0 4px; color:var(--muted); font-size:12px; text-transform:uppercase; font-weight:900; }
    .case-title { margin:0; font-size:30px; line-height:1.05; }
    .pill { display:inline-flex; align-items:center; border:1px solid #b8d9d5; background:#e8f7f4; color:var(--teal); border-radius:999px; padding:5px 10px; font-size:12px; font-weight:900; }
    .scan-frame { background:#111827; border:1px solid #0b1220; border-radius:8px; padding:10px; box-shadow:0 18px 50px rgba(16,24,32,.16); }
    .scan-caption { display:flex; justify-content:space-between; gap:10px; margin-top:10px; }
    .scan-caption span { background:#111827; color:#fff; border:1px solid #1f2937; padding:7px 10px; border-radius:8px; font-size:12px; }
    .panel { background:#fff; border:1px solid var(--line); border-radius:8px; padding:16px; box-shadow:0 8px 24px rgba(16,24,32,.04); margin-top:16px; }
    .panel-head { display:flex; justify-content:space-between; align-items:center; gap:12px; margin-bottom:12px; }
    .panel-head h2 { margin:0; font-size:20px; }
    .findings { display:grid; grid-template-columns:repeat(auto-fit,minmax(190px,1fr)); gap:12px; }
    .finding { border:1px solid var(--line); border-radius:8px; padding:13px; min-width:0; overflow-wrap:anywhere; }
    .finding.active { border-color:var(--teal); box-shadow:0 0 0 3px rgba(15,118,110,.12); }
    .finding-top { display:flex; justify-content:space-between; gap:8px; }
    .finding-name { margin:0; font-size:14px; font-weight:900; }
    .score { font-size:19px; font-weight:900; }
    .bar { height:9px; background:#e2e8f0; border-radius:999px; overflow:hidden; margin-top:9px; }
    .fill { height:100%; border-radius:999px; }
    .high { background:var(--red); } .medium { background:var(--amber); } .low { background:var(--teal); }
    .focus { color:var(--muted); font-size:12px; margin-top:7px; }
    .bottom-grid { display:grid; grid-template-columns:minmax(240px,1fr) minmax(280px,1.4fr); gap:18px; }
    .metric-grid { display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:12px; }
    .metric { background:#f8fafc; border:1px solid var(--line); border-radius:8px; padding:12px; }
    .metric strong { display:block; font-size:24px; } .metric span { color:var(--muted); font-size:12px; }
    .notes { margin:0; padding-left:18px; color:#334155; } .notes li { margin-bottom:8px; }
    @media (max-width:900px) { .topbar { align-items:flex-start; flex-direction:column; } .bottom-grid,.metric-grid { grid-template-columns:1fr; } .scan-caption { flex-direction:column; } }
    </style>
    """,
    unsafe_allow_html=True,
)


def norm(values: np.ndarray) -> np.ndarray:
    values = values.astype(np.float32)
    values -= values.min()
    max_value = values.max()
    return values / max_value if max_value > 0 else values


def xray(variant: int, size: tuple[int, int] = (920, 760)) -> Image.Image:
    width, height = size
    yy, xx = np.mgrid[0:height, 0:width]
    body = np.exp(-(((xx - width * 0.5) / (width * 0.52)) ** 2 + ((yy - height * 0.47) / (height * 0.62)) ** 2))
    lungs = np.exp(-(((xx - width * 0.38) / (width * 0.16)) ** 2 + ((yy - height * 0.43) / (height * 0.31)) ** 2))
    lungs += np.exp(-(((xx - width * 0.62) / (width * 0.16)) ** 2 + ((yy - height * 0.43) / (height * 0.31)) ** 2))
    heart = np.exp(-(((xx - width * 0.51) / (width * (0.17 + 0.02 * variant))) ** 2 + ((yy - height * 0.59) / (height * 0.18)) ** 2))
    ribs = 0.07 * np.sin((yy / height) * math.pi * 18 + ((xx - width * 0.5) / width) ** 2 * 8)
    image = norm(0.18 + 0.62 * body - 0.35 * lungs + 0.28 * heart + ribs)
    rgb = np.dstack([image * 225, image * 235, image * 245]).astype(np.uint8)
    pil = Image.fromarray(rgb).filter(ImageFilter.GaussianBlur(radius=0.9))
    draw = ImageDraw.Draw(pil, "RGBA")
    draw.line((width * 0.5, height * 0.11, width * 0.5, height * 0.85), fill=(235, 245, 255, 92), width=6)
    draw.ellipse((width * 0.28, height * 0.12, width * 0.72, height * 0.91), outline=(230, 240, 250, 72), width=3)
    return pil


def skin(size: tuple[int, int] = (920, 760)) -> Image.Image:
    rng = np.random.default_rng(7)
    width, height = size
    yy, xx = np.mgrid[0:height, 0:width]
    base = np.zeros((height, width, 3), dtype=np.float32)
    base[..., 0] = 232 + 10 * np.sin(xx / 42)
    base[..., 1] = 178 + 8 * np.cos(yy / 51)
    base[..., 2] = 145 + 6 * np.sin((xx + yy) / 77)
    lesion = np.exp(-(((xx - width * 0.52) / (width * 0.19)) ** 2 + ((yy - height * 0.51) / (height * 0.16)) ** 2))
    lesion += 0.45 * np.exp(-(((xx - width * 0.44) / (width * 0.08)) ** 2 + ((yy - height * 0.47) / (height * 0.055)) ** 2))
    lesion += 0.35 * np.exp(-(((xx - width * 0.60) / (width * 0.07)) ** 2 + ((yy - height * 0.58) / (height * 0.05)) ** 2))
    lesion = norm(lesion)
    base[..., 0] -= lesion * 125
    base[..., 1] -= lesion * 102
    base[..., 2] -= lesion * 92
    for _ in range(120):
        px, py, rr = int(rng.integers(0, width)), int(rng.integers(0, height)), int(rng.integers(1, 4))
        base[max(0, py - rr): py + rr, max(0, px - rr): px + rr] -= rng.uniform(8, 24)
    return Image.fromarray(np.clip(base, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(radius=0.5))


def heat(case: dict, index: int, size: tuple[int, int]) -> np.ndarray:
    width, height = size
    yy, xx = np.mgrid[0:height, 0:width]
    if case["dataset"] == "Skin lesion":
        centers, spread = [(0.47, 0.47), (0.55, 0.53), (0.60, 0.58), (0.40, 0.56)], (0.14, 0.12)
    else:
        centers, spread = [(0.52, 0.58), (0.48, 0.68), (0.68, 0.70), (0.39, 0.72)], (0.16, 0.14)
    cx, cy = centers[index % len(centers)]
    sx, sy = spread
    return norm(np.exp(-(((xx - width * cx) / (width * sx)) ** 2 + ((yy - height * cy) / (height * sy)) ** 2)))


def overlay(image: Image.Image, case: dict, index: int, alpha: float) -> Image.Image:
    base = image.convert("RGB").resize((920, 760))
    mask = heat(case, index, base.size)
    colored = np.dstack([
        np.clip(2.7 * mask, 0, 1),
        np.clip(2.4 * (1 - np.abs(mask - 0.55)), 0, 1),
        np.clip(1.7 * (0.35 - mask), 0, 1),
    ])
    mixed = np.asarray(base).astype(np.float32) / 255.0 * (1 - alpha) + colored * alpha
    return Image.fromarray(np.clip(mixed * 255, 0, 255).astype(np.uint8))


def finding_html(findings: list[tuple[str, float, str, str]], active: int) -> str:
    cards = []
    for idx, (name, score, level, focus) in enumerate(findings):
        percent = round(score * 100)
        active_class = " active" if idx == active else ""
        cards.append(
            f"<div class='finding{active_class}'><div class='finding-top'><p class='finding-name'>{name}</p>"
            f"<span class='score'>{percent}%</span></div><div class='bar'><div class='fill {level}' style='width:{percent}%;'></div></div>"
            f"<div class='focus'>Focus: {focus}</div></div>"
        )
    return "".join(cards)


with st.sidebar:
    st.markdown("<div class='brand'><div class='mark'>ML</div><div><p class='brand-title'>MedLens Studio</p><p class='brand-sub'>Research workspace</p></div></div>", unsafe_allow_html=True)
    case_id = st.selectbox("Study Queue", tuple(CASES.keys()))
    backbone = st.selectbox("Backbone", ("DenseNet-121", "EfficientNet-B0", "ResNet-50"))
    freeze = st.checkbox("Freeze backbone", value=False)
    uploaded = st.file_uploader("Upload image", type=("png", "jpg", "jpeg"))

case = CASES[case_id]
st.markdown(f"<div class='topbar'><div><p class='eyebrow'>Inference Review</p><h1 class='case-title'>{case_id}</h1></div><span class='pill'>{backbone}</span></div>", unsafe_allow_html=True)

view = st.radio("Viewer", ("Grad-CAM", "Original"), horizontal=True, label_visibility="collapsed")
left, right = st.columns([1, 1], gap="large")
with left:
    alpha = st.slider("Overlay", 0, 90, 40) / 100
with right:
    names = [finding[0] for finding in case["findings"]]
    target = st.selectbox("Grad-CAM target", names)
active = names.index(target)

if uploaded is not None:
    base_image = Image.open(uploaded).convert("RGB").resize((920, 760))
elif case["dataset"] == "Skin lesion":
    base_image = skin()
else:
    base_image = xray(case["variant"])

shown = base_image if view == "Original" else overlay(base_image, case, active, alpha)
st.markdown("<div class='scan-frame'>", unsafe_allow_html=True)
st.image(shown, use_container_width=True)
st.markdown(f"<div class='scan-caption'><span>{case['modality']}</span><span>{target} Grad-CAM</span></div></div>", unsafe_allow_html=True)

st.markdown(f"<div class='panel'><div class='panel-head'><div><p class='eyebrow'>Predictions</p><h2>Findings</h2></div><span class='pill'>{case['dataset']}</span></div><div class='findings'>{finding_html(case['findings'], active)}</div></div>", unsafe_allow_html=True)

auc, ap, f1 = case["metrics"]
notes = "".join(f"<li>{note}</li>" for note in case["notes"])
mode = "Frozen backbone" if freeze else "Fine-tuning backbone"
st.markdown(
    f"<div class='bottom-grid'><div class='panel'><div class='panel-head'><h2>Validation Snapshot</h2><span class='pill'>preview</span></div>"
    f"<div class='metric-grid'><div class='metric'><strong>{auc}</strong><span>Macro AUC</span></div><div class='metric'><strong>{ap}</strong><span>Avg precision</span></div><div class='metric'><strong>{f1}</strong><span>Micro F1</span></div></div></div>"
    f"<div class='panel'><div class='panel-head'><h2>Interpretability Notes</h2><span class='pill'>{case['findings'][active][2]} salience</span></div><ul class='notes'>{notes}<li>{mode} with {backbone}.</li></ul></div></div>",
    unsafe_allow_html=True,
)
