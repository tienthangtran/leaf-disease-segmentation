"""Demo Streamlit: tải ảnh lá -> xem từng bước -> kết quả phân đoạn và mức độ bệnh.

Chạy:  streamlit run app.py
"""
from pathlib import Path

import numpy as np
import streamlit as st

from src import config as C
from src.analysis import analyze
from src.io_utils import resize_max
from src.metrics import seg_metrics
from src.preprocess import excess_green, preprocess
from src.traditional import leaf_mask, lesion_kmeans, lesion_otsu
from src.visualize import compare_colors, overlay

st.set_page_config(page_title="Phân đoạn bệnh trên lá cây", layout="wide")
st.title("Phân đoạn và phân tích vết bệnh trên lá cây")
st.caption("Kết hợp xử lý ảnh truyền thống (CLAHE, Otsu, K-means, hình thái học) và AI (YOLOv8-seg)")


@st.cache_resource
def load_model(path: str):
    from src.ai_model import LesionSegmenter
    return LesionSegmenter(path)


def decode(file) -> np.ndarray:
    import cv2
    data = np.frombuffer(file.read(), np.uint8)
    return cv2.cvtColor(cv2.imdecode(data, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


with st.sidebar:
    st.header("Tùy chọn")
    weights = st.text_input("Trọng số YOLO", str(C.WEIGHTS / "best.pt"))
    has_model = Path(weights).exists()
    methods = ["Kết hợp (AI + XLA)", "AI thuần", "Otsu", "K-means"] if has_model else ["Otsu", "K-means"]
    if not has_model:
        st.warning("Chưa có weights/best.pt: chỉ chạy được phương pháp truyền thống.")
    method = st.radio("Phương pháp", methods)
    C.YOLO_CONF = st.slider("Ngưỡng tin cậy AI", 0.05, 0.9, C.YOLO_CONF, 0.05)
    C.LESION_MIN_AREA = st.slider("Diện tích vết nhỏ nhất (px)", 0, 300, C.LESION_MIN_AREA, 10)
    gt_file = st.file_uploader("(Tùy chọn) Mask nhãn thật để tính IoU", type=["png"])

up = st.file_uploader("Tải ảnh lá cây", type=["jpg", "jpeg", "png"])
if up is None:
    st.info("Hãy tải một ảnh lá cây lên (có thể lấy từ data/processed/test/images).")
    st.stop()

rgb = resize_max(decode(up))
pre = preprocess(rgb)
leaf = leaf_mask(preprocess(rgb, use_clahe=False))

raw = None
if method == "Otsu":
    lesion = lesion_otsu(pre, leaf)
elif method == "K-means":
    lesion = lesion_kmeans(pre, leaf)
else:
    from src.hybrid import hybrid_segment
    h = hybrid_segment(rgb, load_model(weights), green_leaf=leaf)
    raw = h["raw"]
    lesion = raw if method == "AI thuần" else h["lesion"]

green = leaf
from src.hybrid import leaf_with_lesions
leaf = leaf_with_lesions(green, lesion)     # mask lá để đo: vùng xanh ∪ vết bệnh
a = analyze(lesion, leaf)

tab1, tab2 = st.tabs(["Kết quả", "Các bước trung gian"])
with tab1:
    c1, c2 = st.columns(2)
    c1.image(rgb, caption="Ảnh gốc", width="stretch")
    c2.image(overlay(rgb, lesion, leaf, a["boxes"]), caption="Vết bệnh (đỏ), lá (viền xanh)",
             width="stretch")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Số vết bệnh", a["num_lesions"])
    m2.metric("% diện tích bệnh", f"{a['lesion_percent']:.1f}%")
    m3.metric("Mức độ", a["severity"])
    m4.metric("Vết lớn nhất (px)", a["max_lesion_area"])
    if gt_file is not None:
        import cv2
        gt = cv2.imdecode(np.frombuffer(gt_file.read(), np.uint8), cv2.IMREAD_GRAYSCALE) > 0
        gt = resize_max(gt, is_mask=True)
        if gt.shape == lesion.shape:
            s = seg_metrics(lesion, gt)
            st.write({k: round(v, 4) for k, v in s.items()})
            st.image(compare_colors(lesion, gt), caption="Trắng: đúng | Đỏ: thừa (FP) | Xanh dương: thiếu (FN)")
        else:
            st.error("Kích thước mask nhãn thật không khớp ảnh.")

with tab2:
    exg = excess_green(rgb)
    exg_vis = ((exg - exg.min()) / (np.ptp(exg) + 1e-9) * 255).astype(np.uint8)
    cols = st.columns(3)
    cols[0].image(pre, caption="1. Median + CLAHE (kênh L)", width="stretch")
    cols[1].image(exg_vis, caption="2. Chỉ số ExG (độ xanh)", width="stretch")
    cols[2].image(green.astype(np.uint8) * 255, caption="3. Vùng xanh: ExG + Otsu + đóng + lấp lỗ", width="stretch")
    cols = st.columns(3)
    if raw is not None:
        cols[0].image(raw.astype(np.uint8) * 255, caption="4. Mask thô của YOLOv8-seg", width="stretch")
    cols[1].image(lesion.astype(np.uint8) * 255, caption="5. Mask vết bệnh cuối cùng", width="stretch")
    cols[2].image(leaf.astype(np.uint8) * 255, caption="6. Mask lá để đo = vùng xanh ∪ vết bệnh", width="stretch")
