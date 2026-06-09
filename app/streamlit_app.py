"""
Brain Tumor Segmentation — Streamlit Demo
Phân đoạn khối u não trên ảnh MRI (U-Net + VGG16 + Attention Gate)
"""
import os, io, time
import numpy as np
from PIL import Image
import streamlit as st
import gdown

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Conv2D, Conv2DTranspose, concatenate,
    BatchNormalization, Activation, Multiply, UpSampling2D
)
from tensorflow.keras.applications import VGG16

IMG_SIZE = 256
MODEL_PATH = os.path.join(os.path.dirname(__file__), "model_unet_vgg16_attention.h5")
GDRIVE_FILE_ID = '1OZhq4-n1_Nt1q89XMTjfRVWfH4P-CTUP'

# ── Model Architecture ───────────────────────────────
def conv_bn_relu(x, filters):
    x = Conv2D(filters, 3, padding='same', use_bias=False)(x)
    x = BatchNormalization()(x)
    x = Activation('relu')(x)
    return x

def attention_gate(x, g, filters, prefix=""):
    Wx = Conv2D(filters, 1, padding='same', use_bias=False, name=f"{prefix}_Wx")(x)
    Wg = Conv2D(filters, 1, padding='same', use_bias=False, name=f"{prefix}_Wg")(g)
    if x.shape[1] is not None and g.shape[1] is not None:
        scale = x.shape[1] // g.shape[1]
        if scale > 1:
            Wg = UpSampling2D(size=(scale, scale), name=f"{prefix}_up")(Wg)
    psi = Activation('relu', name=f"{prefix}_relu")(Wx + Wg)
    psi = Conv2D(1, 1, padding='same', activation='sigmoid', name=f"{prefix}_psi")(psi)
    return Multiply(name=f"{prefix}_attended")([x, psi])

def decoder_block(x, skip, filters, prefix=""):
    x = Conv2DTranspose(filters, 2, strides=2, padding='same', name=f"{prefix}_upconv")(x)
    skip_att = attention_gate(skip, x, filters // 2, prefix=f"{prefix}_att")
    x = concatenate([x, skip_att], name=f"{prefix}_concat")
    x = conv_bn_relu(x, filters)
    x = conv_bn_relu(x, filters)
    return x

@st.cache_resource(show_spinner="🧠 Đang tải mô hình AI...")
def load_model():
    if not os.path.exists(MODEL_PATH):
        st.info("Đang tải file mô hình AI (300MB) từ Google Drive. Quá trình này chỉ diễn ra một lần, vui lòng đợi...")
        url = f'https://drive.google.com/uc?id={GDRIVE_FILE_ID}'
        gdown.download(url, MODEL_PATH, quiet=False)

    vgg = VGG16(weights='imagenet', include_top=False, input_shape=(IMG_SIZE, IMG_SIZE, 3))
    vgg.trainable = False
    s1 = vgg.get_layer("block1_conv2").output
    s2 = vgg.get_layer("block2_conv2").output
    s3 = vgg.get_layer("block3_conv3").output
    s4 = vgg.get_layer("block4_conv3").output
    bn = vgg.get_layer("block5_conv3").output
    d4 = decoder_block(bn, s4, 512, "dec4")
    d3 = decoder_block(d4, s3, 256, "dec3")
    d2 = decoder_block(d3, s2, 128, "dec2")
    d1 = decoder_block(d2, s1, 64, "dec1")
    x = Conv2D(32, 3, padding='same')(d1)
    x = conv_bn_relu(x, 32)
    out = Conv2D(1, 1, activation='sigmoid', name='output')(x)
    model = Model(inputs=vgg.input, outputs=out, name='UNet_VGG16_Attention')
    model.load_weights(MODEL_PATH)
    model.predict(np.zeros((1, IMG_SIZE, IMG_SIZE, 3), dtype=np.float32), verbose=0)
    return model

# ── Predict ──────────────────────────────────────────
def create_overlay(orig_arr, mask_bin):
    arr = orig_arr.copy()
    tumor = mask_bin.astype(bool)
    red = np.zeros_like(arr); red[:,:,0] = 255
    arr[tumor] = ((1-0.4)*arr[tumor] + 0.4*red[tumor]).astype(np.uint8)
    h, w = mask_bin.shape
    for i in range(1, h-1):
        for j in range(1, w-1):
            if mask_bin[i,j]==1 and 0 in [mask_bin[i-1,j],mask_bin[i+1,j],mask_bin[i,j-1],mask_bin[i,j+1]]:
                arr[i,j] = [0,255,0]
    return arr

def predict(model, image_bytes):
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    img_resized = img.resize((IMG_SIZE, IMG_SIZE), Image.LANCZOS)
    tensor = np.expand_dims(np.array(img_resized, dtype=np.float32)/255.0, axis=0)
    t0 = time.time()
    pred = model.predict(tensor, verbose=0)[0,:,:,0]
    time_ms = round((time.time()-t0)*1000, 1)
    mask_bin = (pred > 0.5).astype(np.uint8)
    tumor_pct = round(float(np.sum(mask_bin))/(IMG_SIZE*IMG_SIZE)*100, 2)
    overlay = create_overlay(np.array(img_resized), mask_bin)
    mask_img = (mask_bin * 255).astype(np.uint8)
    return {
        "original": np.array(img_resized),
        "mask": mask_img,
        "overlay": overlay,
        "tumor_percent": tumor_pct,
        "has_tumor": tumor_pct > 0.1,
        "time_ms": time_ms,
    }

# ═══════════════════════════════════════════════════════
#  STREAMLIT UI
# ═══════════════════════════════════════════════════════
st.set_page_config(page_title="Brain Tumor Segmentation", page_icon="🧠", layout="wide")

st.markdown("""
<div style="text-align:center; padding:16px 0 8px;">
    <h1 style="font-size:30px;">🧠 Brain Tumor Segmentation</h1>
    <p style="color:gray;">U-Net + VGG16 + Attention Gate · Dice 90.28%</p>
</div>
""", unsafe_allow_html=True)
st.divider()

model = load_model()

# Initialize session state
if "batch_results" not in st.session_state:
    st.session_state.batch_results = None
    st.session_state.batch_names = None
    st.session_state.sel_slice = None

tab1, tab2 = st.tabs(["🖼️ Demo đơn ảnh", "📁 Phân tích bệnh nhân"])

# ── TAB 1 ────────────────────────────────────────────
with tab1:
    uploaded = st.file_uploader("Upload 1 ảnh MRI", type=["png","jpg","jpeg","tif","tiff","bmp"], key="single")
    if uploaded:
        r = predict(model, uploaded.read())
        c1, c2, c3 = st.columns(3)
        c1.metric("Diện tích u", f"{r['tumor_percent']:.2f}%")
        c2.metric("Thời gian", f"{r['time_ms']}ms")
        c3.metric("Trạng thái", "⚠️ Phát hiện u" if r["has_tumor"] else "✅ Bình thường")
        col1, col2, col3 = st.columns(3)
        col1.image(r["original"], caption="Ảnh MRI gốc", use_container_width=True)
        col2.image(r["mask"], caption="Mask dự đoán", use_container_width=True)
        col3.image(r["overlay"], caption="Overlay (vùng u đỏ)", use_container_width=True)

# ── TAB 2 ────────────────────────────────────────────
with tab2:
    files = st.file_uploader(
        "Upload tất cả ảnh MRI của bệnh nhân",
        type=["png","jpg","jpeg","tif","tiff","bmp"],
        accept_multiple_files=True, key="batch"
    )

    if files:
        valid = sorted([f for f in files if "_mask" not in f.name.lower()], key=lambda f: f.name)
        skipped = len(files) - len(valid)
        if skipped > 0:
            st.info(f"✅ Tự động bỏ qua {skipped} file mask. Còn **{len(valid)}** ảnh MRI.")
        else:
            st.info(f"📂 Đã chọn **{len(valid)}** ảnh MRI.")

        if valid and st.button("🚀 Bắt đầu phân tích", type="primary", use_container_width=True):
            results, names = [], []
            bar = st.progress(0, text="Đang xử lý...")
            for i, f in enumerate(valid):
                results.append(predict(model, f.read()))
                names.append(f.name)
                bar.progress((i+1)/len(valid), text=f"Lát {i+1}/{len(valid)}: {f.name}")
            bar.empty()
            # Save to session state so it persists across reruns
            st.session_state.batch_results = results
            st.session_state.batch_names = names
            st.session_state.sel_slice = None

    # ── Show results from session state ──
    if st.session_state.batch_results is not None:
        results = st.session_state.batch_results
        names = st.session_state.batch_names
        total = len(results)
        tumor_n = sum(1 for r in results if r["has_tumor"])

        # Summary
        st.markdown("### 📊 Tổng kết")
        c1,c2,c3,c4 = st.columns(4)
        c1.metric("Tổng lát", total)
        c2.metric("Có khối u", tumor_n)
        c3.metric("Bình thường", total - tumor_n)
        c4.metric("TB thời gian", f"{sum(r['time_ms'] for r in results)/total:.0f}ms")

        st.divider()

        # Brain map
        st.markdown("### 🧠 Phân bố khối u")
        st.caption("Nhấn vào lát cắt để xem chi tiết bên phải")

        col_map, col_detail = st.columns([1, 2])

        with col_map:
            for i, (r, name) in enumerate(zip(results, names)):
                icon = "🔴" if r["has_tumor"] else "🟢"
                label = f"{r['tumor_percent']:.1f}%" if r["has_tumor"] else "OK"
                is_selected = (st.session_state.sel_slice == i)
                btn_type = "primary" if is_selected else "secondary"
                if st.button(f"{icon} Lát {i+1}: {label}", key=f"s{i}", use_container_width=True, type=btn_type):
                    st.session_state.sel_slice = i
                    st.rerun()

        with col_detail:
            sel = st.session_state.sel_slice
            if sel is not None and sel < len(results):
                r = results[sel]
                st.markdown(f"**Lát {sel+1}: {names[sel]}**")
                if r["has_tumor"]:
                    st.error(f"⚠️ Phát hiện u — Diện tích: {r['tumor_percent']:.2f}%")
                else:
                    st.success("✅ Bình thường — Không phát hiện khối u")
                d1, d2 = st.columns(2)
                d1.image(r["original"], caption="Ảnh gốc", use_container_width=True)
                d2.image(r["overlay"], caption="Overlay (vùng u đỏ)", use_container_width=True)
            else:
                st.info("👆 Nhấn vào 1 lát cắt bên trái để xem chi tiết")

        st.divider()

        # Gallery
        st.markdown("### 🖼️ Tất cả lát cắt")
        cols_per_row = 6
        for row in range(0, total, cols_per_row):
            cols = st.columns(cols_per_row)
            for j, col in enumerate(cols):
                idx = row + j
                if idx >= total: break
                r = results[idx]
                with col:
                    st.image(r["overlay"], use_container_width=True)
                    st.caption(f"#{idx+1} {'🔴'+str(r['tumor_percent'])+'%' if r['has_tumor'] else '🟢OK'}")

        # Reset button
        st.divider()
        if st.button("↩ Phân tích bệnh nhân khác", use_container_width=True):
            st.session_state.batch_results = None
            st.session_state.batch_names = None
            st.session_state.sel_slice = None
            st.rerun()
