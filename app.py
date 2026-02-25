import os
import numpy as np
import streamlit as st
import tensorflow as tf
import keras
from PIL import Image, ImageOps
import matplotlib.pyplot as plt
from pathlib import Path

# -----------------------
# Page config
# -----------------------
st.set_page_config(page_title="Vegetable Classifier", layout="wide", page_icon="🥦")

# -----------------------
# Global Style (CSS)
# -----------------------
st.markdown(
    """
    <style>
      .stApp {
        background: radial-gradient(1200px 800px at 10% 10%, rgba(76, 175, 80, 0.10), transparent 60%),
                    radial-gradient(900px 600px at 90% 20%, rgba(255, 152, 0, 0.10), transparent 55%),
                    radial-gradient(900px 600px at 30% 90%, rgba(33, 150, 243, 0.10), transparent 50%);
      }
      .block-container { padding-top: 1.2rem; }
      .card {
        border: 1px solid rgba(255,255,255,0.12);
        background: rgba(255, 255, 255, 0.05);
        border-radius: 16px;
        padding: 16px 16px;
        box-shadow: 0 10px 25px rgba(0,0,0,0.15);
        backdrop-filter: blur(10px);
      }
      .badge {
        display: inline-block;
        padding: 6px 10px;
        border-radius: 999px;
        font-weight: 600;
        font-size: 12px;
        border: 1px solid rgba(255,255,255,0.18);
        background: rgba(255,255,255,0.08);
      }
      .pill {
        display: inline-block;
        padding: 6px 10px;
        border-radius: 999px;
        font-weight: 600;
        font-size: 12px;
        border: 1px solid rgba(255,255,255,0.18);
      }
      .pill-good { background: rgba(76,175,80,0.20); }
      .pill-mid  { background: rgba(255,152,0,0.20); }
      .pill-low  { background: rgba(244,67,54,0.20); }
      section[data-testid="stSidebar"] { border-right: 1px solid rgba(255,255,255,0.10); }
    </style>
    """,
    unsafe_allow_html=True
)

# -----------------------
# Header
# -----------------------
left, right = st.columns([1.3, 1])
with left:
    st.markdown("## 🥦🥕 Vegetable Classifier")
    st.markdown(
        '<span class="badge">ResNet50 • Auto-load (.keras / SavedModel) • Camera Mode Fix</span>',
        unsafe_allow_html=True
    )
    st.caption("Preprocess: resize(224×224) + RGB + /255. Camera mode crops center & stabilizes brightness.")
with right:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown("**Tips**")
    st.markdown("- Best: real vegetable (not a screen)\n- Fill most of the frame\n- Good lighting, low glare")
    st.markdown("</div>", unsafe_allow_html=True)

# -----------------------
# Class names (MUST match Kaggle train_ds.class_names order)
# -----------------------
CLASS_NAMES = [
    "Bean",
    "Bitter Gourd",
    "Bottle Gourd",
    "Brinjal",
    "Broccoli",
    "Cabbage",
    "Capsicum",
    "Carrot",
    "Cauliflower",
    "Cucumber",
    "Papaya",
    "Potato",
    "Pumpkin",
    "Radish",
    "Tomato",
]
NUM_CLASSES = len(CLASS_NAMES)  # 15

# -----------------------
# Sidebar
# -----------------------
st.sidebar.header("⚙️ Settings")

BASE_DIR = Path(__file__).resolve().parent
candidates = [
    BASE_DIR / "resnet50_inference.keras",
    BASE_DIR / "vegetable_classifier_fixed.keras",
    BASE_DIR / "veg_resnet_export",
    BASE_DIR / "veg_fixed_savedmodel",
    BASE_DIR / "vegetable_classifier_sm",
]
default_model_path = next((p for p in candidates if p.exists()), candidates[0])

model_path = st.sidebar.text_input(
    "Model path (.keras file OR SavedModel folder)",
    value=str(default_model_path)
)
endpoint = st.sidebar.text_input("SavedModel endpoint (dirs only)", value="serving_default")

st.sidebar.markdown("---")
st.sidebar.subheader("🧪 Unknown Rejection (Entropy + Margin)")

enable_rejection = st.sidebar.checkbox("Enable Unknown Rejection", value=True)

# Good starting defaults (tune with a few veg + fruit images):
min_top1 = st.sidebar.slider("Min Top-1 prob (top1)", 0.50, 0.99, 0.85, 0.01,
                             help="Reject if highest probability is below this.")
min_margin = st.sidebar.slider("Min Margin (top1 - top2)", 0.00, 0.90, 0.30, 0.01,
                               help="Reject if model is unsure between top classes.")
max_entropy = st.sidebar.slider("Max Entropy", 0.10, 3.50, 0.90, 0.05,
                                help="Reject if probability distribution is too 'spread' (uncertain).")

st.sidebar.markdown("---")
st.sidebar.subheader("📷 Camera Mode (Fix)")
enable_camera_mode = st.sidebar.checkbox("Enable Camera Mode (crop + stabilize)", value=True)
crop_ratio = st.sidebar.slider("Center crop ratio", 0.50, 0.95, 0.70, 0.01,
                               help="Lower = stronger crop (removes background).")
brightness_factor = st.sidebar.slider("Brightness factor", 0.70, 1.20, 0.95, 0.01,
                                      help="Slightly reduce brightness for overexposed camera shots.")
auto_orient = st.sidebar.checkbox("Auto-orient (EXIF rotate)", value=True)

st.sidebar.markdown("---")
show_debug = st.sidebar.checkbox("Show debug info", value=True)
show_model_input_preview = st.sidebar.checkbox("Show model input preview (224x224)", value=True)

# -----------------------
# Utilities
# -----------------------
def center_crop(img: Image.Image, ratio: float) -> Image.Image:
    w, h = img.size
    side = int(min(w, h) * ratio)
    left = (w - side) // 2
    top = (h - side) // 2
    return img.crop((left, top, left + side, top + side))

def preprocess_image(img: Image.Image, camera_mode: bool, ratio: float, bright: float, do_orient: bool) -> tuple[np.ndarray, Image.Image]:
    """
    Returns:
      - x: np array (1,224,224,3) scaled [0,1]
      - preview_img: PIL image after crop/resize used for inference (for debug preview)
    """
    if do_orient:
        img = ImageOps.exif_transpose(img)

    img = img.convert("RGB")

    if camera_mode:
        img = center_crop(img, ratio)

        arr0 = np.array(img).astype("float32")
        arr0 = np.clip(arr0 * bright, 0, 255).astype("uint8")
        img = Image.fromarray(arr0)

    preview = img.resize((224, 224))
    arr = np.array(preview).astype("float32") / 255.0
    x = np.expand_dims(arr, axis=0)
    return x, preview

def _load_savedmodel(savedmodel_path: str, endpoint_name: str) -> keras.Model:
    try:
        tfsml = keras.layers.TFSMLayer(savedmodel_path, call_endpoint=endpoint_name)
    except Exception as e:
        st.error("Failed to load SavedModel; endpoint may be wrong.")
        st.exception(e)
        st.info("Try endpoint='serve' or verify SavedModel signatures in the export env.")
        st.stop()

    inp = keras.Input(shape=(224, 224, 3), dtype=tf.float32, name="input")
    out = tfsml(inp)
    if isinstance(out, dict):
        out = list(out.values())[0]
    return keras.Model(inputs=inp, outputs=out, name="veg_infer_tfsmlayer")

def _load_keras_file(file_path: str) -> keras.Model:
    try:
        return keras.models.load_model(file_path, compile=False, safe_mode=False)
    except Exception as e1:
        try:
            return tf.keras.models.load_model(file_path, compile=False)
        except Exception as e2:
            st.error("Failed to load .keras with both Keras and tf.keras.")
            st.exception(e1)
            st.exception(e2)
            st.stop()

@st.cache_resource(show_spinner=True)
def load_model_any(path: str, endpoint_name: str) -> keras.Model:
    p = Path(path)
    if not p.exists():
        st.error(f"Model path not found:\n{path}")
        st.info("Put a .keras file or SavedModel folder next to app.py or paste full path.")
        st.stop()
    if p.is_file():
        return _load_keras_file(str(p))
    if p.is_dir():
        return _load_savedmodel(str(p), endpoint_name)
    st.error("Path exists but is neither file nor folder.")
    st.stop()

def topk(probs: np.ndarray, k: int = 5):
    idx = np.argsort(probs)[::-1][:k]
    return [(CLASS_NAMES[i] if i < len(CLASS_NAMES) else f"class_{i}", float(probs[i])) for i in idx]

def confidence_pill(conf_percent: float) -> str:
    if conf_percent >= 80:
        return '<span class="pill pill-good">High confidence ✅</span>'
    if conf_percent >= 40:
        return '<span class="pill pill-mid">Medium confidence ⚠️</span>'
    return '<span class="pill pill-low">Low confidence ❗</span>'

# --- Option 1: Entropy + Margin gating ---
def entropy_of_probs(p: np.ndarray, eps: float = 1e-12) -> float:
    p = np.asarray(p, dtype=np.float64)
    p = np.clip(p, eps, 1.0)
    return float(-np.sum(p * np.log(p)))

def reject_unknown(probs: np.ndarray, top1_thr: float, margin_thr: float, entropy_thr: float):
    probs = np.asarray(probs, dtype=np.float64)

    top1 = float(np.max(probs))
    # second best
    top2 = float(np.partition(probs, -2)[-2])
    margin = top1 - top2

    ent = entropy_of_probs(probs)

    # rejection rule
    reject = (top1 < top1_thr) or (margin < margin_thr) or (ent > entropy_thr)
    dbg = {"top1": top1, "top2": top2, "margin": margin, "entropy": ent}
    return reject, dbg

# -----------------------
# Load model
# -----------------------
with st.spinner("Loading model..."):
    model = load_model_any(model_path, endpoint)

# -----------------------
# Main layout
# -----------------------
st.markdown("---")
col1, col2 = st.columns([1.15, 1])

# Input
with col1:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown("### 📷 Input")
    input_method = st.radio("Input Method", ["Upload Image", "Use Camera"], horizontal=True)

    img = None
    if input_method == "Upload Image":
        file = st.file_uploader("Upload image (jpg / png / webp)", type=["jpg", "jpeg", "png", "webp"])
        if file:
            img = Image.open(file)
    else:
        cam = st.camera_input("Take a photo")
        if cam:
            img = Image.open(cam)

    if img is not None:
        st.image(img, caption="Raw input", use_column_width=True)
    else:
        st.info("Choose an image to start.")
    st.markdown("</div>", unsafe_allow_html=True)

# Prediction
with col2:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown("### 🧠 Prediction")

    if img is None:
        st.caption("No image yet.")
        st.markdown("</div>", unsafe_allow_html=True)
    else:
        cam_mode_now = (input_method == "Use Camera") and enable_camera_mode
        x, preview_img = preprocess_image(
            img,
            camera_mode=cam_mode_now,
            ratio=crop_ratio,
            bright=brightness_factor,
            do_orient=auto_orient
        )

        if show_model_input_preview:
            st.markdown("**Model input (after preprocess)**")
            st.image(preview_img, width=224)

        # Run inference
        y = model(x, training=False)
        if isinstance(y, dict):
            y = list(y.values())[0]
        probs = y.numpy()[0]

        best_idx = int(np.argmax(probs))
        best_conf = float(probs[best_idx]) * 100.0
        best_name = CLASS_NAMES[best_idx] if best_idx < len(CLASS_NAMES) else f"class_{best_idx}"

        # ---- Apply rejection (Entropy + Margin gating) ----
        reject = False
        dbg = {}
        if enable_rejection:
            reject, dbg = reject_unknown(probs, min_top1, min_margin, max_entropy)

        if reject:
            st.markdown("## 🚫 Unknown / Not a vegetable")
            st.error("Rejected by uncertainty gate (entropy/margin). This image is likely out-of-dataset.")
            st.metric("Top-1 confidence", f"{best_conf:.2f}%")
            st.markdown(confidence_pill(best_conf), unsafe_allow_html=True)

            if show_debug:
                st.markdown("#### Gate metrics")
                st.write({
                    "top1": f"{dbg['top1']*100:.2f}%",
                    "top2": f"{dbg['top2']*100:.2f}%",
                    "margin": f"{dbg['margin']*100:.2f}%",
                    "entropy": f"{dbg['entropy']:.4f}",
                    "thresholds": {
                        "min_top1": min_top1,
                        "min_margin": min_margin,
                        "max_entropy": max_entropy
                    }
                })

                top5 = topk(probs, 5)
                st.markdown("#### Top-5 probabilities")
                st.table([{"Class": n, "Probability": f"{p*100:.2f}%"} for n, p in top5])
                st.caption(f"Camera mode used: **{cam_mode_now}**")

            st.markdown("</div>", unsafe_allow_html=True)
            st.stop()

        # Normal prediction
        st.markdown(f"## {best_name}")
        st.progress(min(max(best_conf / 100.0, 0.0), 1.0))

        k1, k2 = st.columns(2)
        with k1:
            st.metric("Confidence", f"{best_conf:.2f}%")
        with k2:
            st.markdown(confidence_pill(best_conf), unsafe_allow_html=True)

        # Show gate debug even if accepted (optional)
        if show_debug and enable_rejection:
            _, dbg_acc = reject_unknown(probs, min_top1, min_margin, max_entropy)
            st.caption(
                f"Gate metrics — top1: {dbg_acc['top1']*100:.2f}% | "
                f"margin: {dbg_acc['margin']*100:.2f}% | "
                f"entropy: {dbg_acc['entropy']:.4f}"
            )

        top5 = topk(probs, 5)
        st.markdown("#### Top-5 probabilities")
        st.table([{"Class": n, "Probability": f"{p*100:.2f}%"} for n, p in top5])

        names = [n for n, _ in top5][::-1]
        vals = [p for _, p in top5][::-1]
        fig = plt.figure(figsize=(6, 3.8))
        plt.barh(names, vals)
        plt.xlabel("Probability")
        st.pyplot(fig, clear_figure=True)

        if show_debug:
            st.caption(f"Camera mode used: **{cam_mode_now}**")

        st.markdown("</div>", unsafe_allow_html=True)

# -----------------------
# Debug panel
# -----------------------
if show_debug:
    st.markdown("---")
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown("### 🪵 Debug")

    c1, c2, c3 = st.columns(3)
    p = Path(model_path)

    with c1:
        st.write("**Versions**")
        st.write("TF:", tf.__version__)
        st.write("Keras:", keras.__version__)

    with c2:
        st.write("**Model Path**")
        st.write("CWD:", os.getcwd())
        st.write("Exists:", p.exists())
        st.write("Is dir:", p.is_dir())
        st.write("Endpoint:", endpoint)

    with c3:
        st.write("**Model Info**")
        st.write("Output shape:", getattr(model, "output_shape", None))
        st.write("Classes:", len(CLASS_NAMES))
        st.write("Rejection enabled:", enable_rejection)
        st.write("min_top1:", min_top1)
        st.write("min_margin:", min_margin)
        st.write("max_entropy:", max_entropy)

    st.markdown("</div>", unsafe_allow_html=True)
