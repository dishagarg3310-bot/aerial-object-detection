"""Aerial Object Classification & Detection (Bird vs Drone) - Streamlit app."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
IMG_SIZE = (224, 224)

# label shown in UI -> (model file, results key, one-line note)
CLASSIFIERS = {
    "EfficientNetB0": ("efficientnetb0.keras", "efficientnetb0", "Light and accurate"),
    "ResNet50": ("resnet50.keras", "resnet50", "Most accurate, largest"),
    "MobileNetV2": ("mobilenetv2.keras", "mobilenetv2", "Fastest and smallest"),
    "Custom CNN": ("custom_cnn.keras", "custom_cnn", "Baseline built from scratch"),
}
YOLO_PATH = MODELS / "yolov8s_best.pt"

st.set_page_config(page_title="Bird vs Drone | Aerial AI", page_icon="🛰️", layout="wide")

# ------------------------------------------------------------------ styling
st.markdown(
    """
<style>
.block-container {padding-top: 1.6rem; max-width: 1250px;}
#MainMenu, footer {visibility: hidden;}

.hero {
    background: linear-gradient(120deg, #0f172a 0%, #1e3a8a 55%, #0891b2 100%);
    border-radius: 20px; padding: 34px 40px; margin-bottom: 22px; color: #fff;
    box-shadow: 0 10px 30px rgba(8, 145, 178, 0.25);
}
.hero h1 {margin: 0; font-size: 2.3rem; font-weight: 800; color: #fff;}
.hero p {margin: 8px 0 0 0; font-size: 1.05rem; color: #cbd5e1;}
.pill {
    display: inline-block; padding: 4px 12px; margin: 14px 8px 0 0; border-radius: 999px;
    background: rgba(255,255,255,0.14); font-size: 0.82rem; color: #e2e8f0;
}

.card {
    border: 1px solid rgba(148,163,184,0.28); border-radius: 16px; padding: 20px 22px;
    background: rgba(148,163,184,0.07); height: 100%;
}
.card h4 {margin: 0 0 6px 0;}
.card p {margin: 0; opacity: 0.8; font-size: 0.95rem;}

.result {
    border-radius: 18px; padding: 26px; text-align: center; color: #fff; margin-bottom: 14px;
}
.result.bird {background: linear-gradient(135deg, #059669, #10b981);}
.result.drone {background: linear-gradient(135deg, #dc2626, #f97316);}
.result .emoji {font-size: 3rem; line-height: 1;}
.result .label {font-size: 2.3rem; font-weight: 800; letter-spacing: 2px; margin-top: 6px;}
.result .conf {font-size: 1.05rem; opacity: 0.95;}

.prob-row {display: flex; justify-content: space-between; font-size: 0.92rem; margin: 10px 0 4px 0;}
.bar {height: 10px; border-radius: 6px; background: rgba(148,163,184,0.25); overflow: hidden;}
.fill {height: 100%; border-radius: 6px;}

.tile {
    border-radius: 14px; padding: 16px; text-align: center;
    border: 1px solid rgba(148,163,184,0.28); background: rgba(148,163,184,0.07);
}
.tile .num {font-size: 1.9rem; font-weight: 800;}
.tile .cap {font-size: 0.85rem; opacity: 0.75;}

[data-testid="stImage"] img {border-radius: 14px;}
div[data-testid="stFileUploader"] section {
    border: 2px dashed rgba(8,145,178,0.6); border-radius: 16px;
}
.stTabs [data-baseweb="tab"] {font-weight: 600; font-size: 1rem;}
</style>
""",
    unsafe_allow_html=True,
)


# ------------------------------------------------------------------ model helpers
@st.cache_resource(show_spinner="Loading classification model...")
def load_classifier(file_name):
    from tensorflow import keras

    return keras.models.load_model(MODELS / file_name, compile=False)


@st.cache_resource(show_spinner="Loading YOLOv8 model...")
def load_yolo():
    from ultralytics import YOLO

    return YOLO(str(YOLO_PATH))


def classify(model, image):
    """Return drone probability (sigmoid output) for one PIL image."""
    resized = image.convert("RGB").resize(IMG_SIZE, Image.BILINEAR)
    batch = np.expand_dims(np.asarray(resized, dtype="float32"), axis=0)  # raw 0-255
    return float(model.predict(batch, verbose=0)[0][0])


def detect(model, image, conf):
    """Run YOLOv8, return (annotated RGB array, list of (label, score))."""
    result = model.predict(image.convert("RGB"), imgsz=416, conf=conf, verbose=False)[0]
    annotated = result.plot()[..., ::-1]  # BGR -> RGB
    found = [(result.names[int(b.cls)], float(b.conf)) for b in result.boxes]
    return annotated, found


def prob_bar(name, value, color):
    return (
        f'<div class="prob-row"><span>{name}</span><span><b>{value:.1%}</b></span></div>'
        f'<div class="bar"><div class="fill" style="width:{value * 100:.1f}%;'
        f'background:{color}"></div></div>'
    )


def load_results():
    rows = []
    for name, (_, key, _) in CLASSIFIERS.items():
        path = REPORTS / f"{key}_test.json"
        if path.exists():
            data = json.loads(path.read_text())
            rows.append(
                {
                    "Model": name,
                    "Accuracy": data["test_accuracy"],
                    "Precision": data["precision"],
                    "Recall": data["recall"],
                    "F1": data["f1"],
                    "Train time (min)": round(data["train_time_min"], 1),
                    "Params (M)": round(data["params"] / 1e6, 2),
                    "Size (MB)": round(data["model_size_mb"], 1),
                }
            )
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ hero
st.markdown(
    """
<div class="hero">
  <h1>🛰️ Aerial Object Classification &amp; Detection</h1>
  <p>Is it a bird or a drone? Upload an image and let deep learning decide.</p>
  <span class="pill">Custom CNN</span><span class="pill">ResNet50</span>
  <span class="pill">MobileNetV2</span><span class="pill">EfficientNetB0</span>
  <span class="pill">YOLOv8</span>
</div>
""",
    unsafe_allow_html=True,
)

available = {n: v for n, v in CLASSIFIERS.items() if (MODELS / v[0]).exists()}
yolo_available = YOLO_PATH.exists()

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.markdown("### ⚙️ Settings")
    if available:
        choice = st.selectbox("Classification model", list(available))
        st.caption(available[choice][2])
    else:
        choice = None
        st.error("No classification model found in the models/ folder.")
    run_detection = st.toggle("YOLOv8 detection", value=yolo_available, disabled=not yolo_available)
    conf = st.slider("Detection confidence", 0.10, 0.90, 0.40, 0.05,
                     help="Higher value removes low-confidence boxes.")
    st.markdown("---")
    st.markdown("### 🎨 Legend")
    st.markdown("🟦 **Blue box** = bird  \n🟦 **Cyan box** = drone")
    st.markdown("---")
    st.caption("Built with TensorFlow, Ultralytics YOLOv8 and Streamlit.")

tab_predict, tab_compare, tab_about = st.tabs(["🔍 Predict", "📊 Model comparison", "ℹ️ About"])

# ------------------------------------------------------------------ predict tab
with tab_predict:
    uploaded = st.file_uploader("Drop an image here (JPG or PNG)", type=["jpg", "jpeg", "png"])

    if uploaded is None:
        c1, c2, c3 = st.columns(3)
        c1.markdown('<div class="card"><h4>1️⃣ Upload</h4><p>Add an aerial photo of a bird or a drone.</p></div>',
                    unsafe_allow_html=True)
        c2.markdown('<div class="card"><h4>2️⃣ Classify</h4><p>A deep learning model predicts Bird or Drone with a confidence score.</p></div>',
                    unsafe_allow_html=True)
        c3.markdown('<div class="card"><h4>3️⃣ Detect</h4><p>YOLOv8 draws a box around every bird and drone it finds.</p></div>',
                    unsafe_allow_html=True)
    else:
        image = Image.open(uploaded)
        left, right = st.columns([1, 1], gap="large")

        with left:
            st.markdown("#### 🖼️ Your image")
            st.image(image)

        with right:
            st.markdown("#### 🧠 Classification")
            if choice:
                drone_prob = classify(load_classifier(available[choice][0]), image)
                is_drone = drone_prob >= 0.5
                label = "DRONE" if is_drone else "BIRD"
                confidence = drone_prob if is_drone else 1 - drone_prob
                st.markdown(
                    f'<div class="result {"drone" if is_drone else "bird"}">'
                    f'<div class="emoji">{"🚁" if is_drone else "🐦"}</div>'
                    f'<div class="label">{label}</div>'
                    f'<div class="conf">{confidence:.1%} confidence</div></div>',
                    unsafe_allow_html=True,
                )
                st.markdown(
                    prob_bar("🐦 Bird", 1 - drone_prob, "#10b981")
                    + prob_bar("🚁 Drone", drone_prob, "#f97316"),
                    unsafe_allow_html=True,
                )
                st.caption(f"Model used: {choice}")
            else:
                st.warning("Add model files to the models/ folder.")

        if run_detection:
            st.markdown("---")
            st.markdown("#### 🎯 YOLOv8 detection")
            annotated, found = detect(load_yolo(), image, conf)
            n_bird = sum(1 for n, _ in found if n == "bird")
            n_drone = sum(1 for n, _ in found if n == "drone")
            d_left, d_right = st.columns([3, 2], gap="large")
            with d_left:
                st.image(annotated)
            with d_right:
                t1, t2 = st.columns(2)
                t1.markdown(f'<div class="tile"><div class="num">🐦 {n_bird}</div><div class="cap">birds</div></div>',
                            unsafe_allow_html=True)
                t2.markdown(f'<div class="tile"><div class="num">🚁 {n_drone}</div><div class="cap">drones</div></div>',
                            unsafe_allow_html=True)
                st.write("")
                if found:
                    table = pd.DataFrame(
                        [{"Object": n.title(), "Confidence": f"{s:.1%}"} for n, s in found]
                    )
                    st.dataframe(table, hide_index=True)
                else:
                    st.info("No objects found. Try lowering the confidence slider.")

# ------------------------------------------------------------------ comparison tab
with tab_compare:
    st.markdown("#### Test-set results of all models")
    df = load_results()
    if df.empty:
        st.info("No results found in the reports/ folder yet.")
    else:
        st.dataframe(
            df.style.format({"Accuracy": "{:.4f}", "Precision": "{:.4f}", "Recall": "{:.4f}", "F1": "{:.4f}"}),
            hide_index=True,
        )
        st.bar_chart(df.set_index("Model")[["Accuracy", "Precision", "Recall", "F1"]])
    st.caption("Precision, Recall and F1 are for the drone class. Numbers come from the reports/ folder.")

    chart = REPORTS / "model_comparison.png"
    if chart.exists():
        st.image(str(chart), caption="Model comparison chart")

    yolo_dir = REPORTS / "yolo"
    shown = [yolo_dir / n for n in ("results.png", "confusion_matrix.png", "BoxPR_curve.png")
             if (yolo_dir / n).exists()]
    if shown:
        st.markdown("#### YOLOv8 training results")
        cols = st.columns(len(shown))
        for col, path in zip(cols, shown):
            col.image(str(path), caption=path.stem.replace("_", " "))

# ------------------------------------------------------------------ about tab
with tab_about:
    a, b = st.columns(2, gap="large")
    a.markdown(
        """
<div class="card"><h4>📌 The problem</h4>
<p>Telling drones and birds apart matters for airport bird-strike prevention,
restricted-airspace security and wildlife monitoring. This app classifies an image
as bird or drone and locates the objects with bounding boxes.</p></div>
""",
        unsafe_allow_html=True,
    )
    b.markdown(
        """
<div class="card"><h4>🛠️ How it works</h4>
<p><b>Classification:</b> images are resized to 224x224 and passed to a CNN or a
fine-tuned ImageNet model.<br><b>Detection:</b> YOLOv8s trained on the
bird/drone detection dataset.</p></div>
""",
        unsafe_allow_html=True,
    )
