# Load CSS global
with open("style.css") as f:
    st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

# pages/2_🛠️_Image_Processing_Tools.py
import streamlit as st
from PIL import Image
import numpy as np
import io

from utils.transformations import apply_translation, apply_scaling, apply_rotation, apply_shearing, apply_reflection
from utils.convolution import apply_blur, apply_sharpen
from utils.background_removal import remove_background

st.title("🛠️ Image Processing Tools")

mode = st.sidebar.selectbox(
    "Pilih Operasi:",
    ["Translation", "Scaling", "Rotation", "Shearing", "Reflection",
     "Blur (Convolution)", "Sharpen (Convolution)",
     "Background Removal"]
)

uploaded = st.file_uploader("Upload gambar...", type=["jpg","jpeg","png"])
if not uploaded:
    st.info("Silakan upload gambar di sini.")
    st.stop()

# load image as RGB numpy
image = Image.open(uploaded).convert("RGB")
img_np = np.array(image)

st.subheader("Original Image")
st.image(image, use_column_width=True)

if mode == "Translation":
    st.sidebar.header("Parameter - Translation")
    tx = st.sidebar.slider("Geser X (px)", -300, 300, 50)
    ty = st.sidebar.slider("Geser Y (px)", -300, 300, 50)
    res = apply_translation(img_np, tx, ty)
    st.subheader(f"Result — Translation tx={tx}, ty={ty}")
    st.image(res, use_column_width=True)

elif mode == "Scaling":
    st.sidebar.header("Parameter - Scaling")
    sx = st.sidebar.slider("Scale X", 0.1, 3.0, 1.0)
    sy = st.sidebar.slider("Scale Y", 0.1, 3.0, 1.0)
    res = apply_scaling(img_np, sx, sy)
    st.subheader(f"Result — Scaling sx={sx:.2f}, sy={sy:.2f}")
    st.image(res, use_column_width=True)

elif mode == "Rotation":
    st.sidebar.header("Parameter - Rotation")
    angle = st.sidebar.slider("Angle (deg)", -180, 180, 30)
    res = apply_rotation(img_np, angle)
    st.subheader(f"Result — Rotation angle={angle}°")
    st.image(res, use_column_width=True)

elif mode == "Shearing":
    st.sidebar.header("Parameter - Shearing")
    shx = st.sidebar.slider("Shear X", -1.0, 1.0, 0.2)
    shy = st.sidebar.slider("Shear Y", -1.0, 1.0, 0.0)
    res = apply_shearing(img_np, shx, shy)
    st.subheader(f"Result — Shearing shx={shx:.2f}, shy={shy:.2f}")
    st.image(res, use_column_width=True)

elif mode == "Reflection":
    st.sidebar.header("Parameter - Reflection")
    axis = st.sidebar.radio("Axis", ["horizontal", "vertical"])
    res = apply_reflection(img_np, axis)
    st.subheader(f"Result — Reflection axis={axis}")
    st.image(res, use_column_width=True)

elif mode == "Blur (Convolution)":
    st.sidebar.header("Parameter - Blur")
    # optional: kernel size choice (we only implemented 3x3)
    res = apply_blur(img_np)
    st.subheader("Result — Blur (3x3 average kernel)")
    st.image(res, use_column_width=True)

elif mode == "Sharpen (Convolution)":
    st.sidebar.header("Parameter - Sharpen")
    res = apply_sharpen(img_np)
    st.subheader("Result — Sharpen (3x3 sharpen kernel)")
    st.image(res, use_column_width=True)

elif mode == "Background Removal":
    st.sidebar.header("Background Removal Options")
    method = st.sidebar.selectbox("Metode", ["HSV Threshold", "GrabCut"])
    if method == "HSV Threshold":
        st.sidebar.write("Opsional: atur range HSV (OpenCV scale H:0-180)")
        hmin = st.sidebar.slider("H min", 0, 180, 0)
        smin = st.sidebar.slider("S min", 0, 255, 0)
        vmin = st.sidebar.slider("V min", 0, 255, 0)
        hmax = st.sidebar.slider("H max", 0, 180, 180)
        smax = st.sidebar.slider("S max", 0, 255, 255)
        vmax = st.sidebar.slider("V max", 0, 255, 220)
        res = remove_background(img_np, "HSV Threshold", hsv_lower=(hmin,smin,vmin), hsv_upper=(hmax,smax,vmax))
    else:
        res = remove_background(img_np, "GrabCut")
    st.subheader(f"Result — Background Removal ({method})")
    st.image(res, use_column_width=True)
