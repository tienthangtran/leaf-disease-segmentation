"""Pipeline kết hợp xử lý ảnh truyền thống và AI.

Pipeline:
  ảnh -> YOLOv8-seg ------------------------------> mask vết bệnh thô
      -> [hậu xử lý hình thái]: mở, đóng, lấp lỗ, bỏ vùng nhỏ -> mask VẾT BỆNH
  ảnh -> ExG + Otsu (vùng xanh) ∪ mask vết bệnh -> đóng + lấp lỗ -> mask LÁ   (AI hỗ trợ XLA)
      -> [phân tích]: số vết, diện tích từng vết, % diện tích lá bị bệnh, mức độ

Vì sao mask lá là HỢP (vùng xanh ∪ vết bệnh) chứ không phải lá dùng để CẮT dự đoán AI:
  thực nghiệm trên tập val cho thấy mask lá truyền thống (ExG + Otsu) hỏng trên ảnh cận cảnh
  (Otsu chia chính chiếc lá thành phần "xanh hơn" / "kém xanh" — phần kém xanh lại là vùng bệnh).
  Dùng nó để lọc dự đoán AI xóa ~47% pixel AI và hạ IoU từ 0,52 xuống 0,28.
  Cờ use_leaf_constraint=True bật lại bước lọc này để chạy thí nghiệm so sánh (mục 4.6, 5.4 báo cáo).
"""
import cv2
import numpy as np

from . import config as C
from .morphology import closing, fill_holes, opening, remove_small
from .preprocess import preprocess
from .traditional import leaf_mask


def leaf_component_filter(mask: np.ndarray, leaf: np.ndarray, min_frac: float = C.LEAF_OVERLAP_MIN) -> np.ndarray:
    """Giữ nguyên vẹn các vùng liên thông của mask có >= min_frac diện tích nằm trong lá."""
    n, labels = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
    if n <= 1:
        return mask.astype(bool)
    area = np.bincount(labels.ravel(), minlength=n)
    inside = np.bincount(labels[leaf].ravel(), minlength=n)
    keep = inside / np.maximum(area, 1) >= min_frac
    keep[0] = False
    return keep[labels]


def refine(raw: np.ndarray, leaf: np.ndarray | None = None, *, use_leaf_constraint: bool = False,
           use_postprocess: bool = True) -> np.ndarray:
    m = raw.astype(bool)
    if use_leaf_constraint:
        m = leaf_component_filter(m, leaf)
    if use_postprocess:
        m = opening(m, 3)
        m = closing(m, 5)
        m = fill_holes(m)
        m = remove_small(m, C.LESION_MIN_AREA)
    return m


def leaf_with_lesions(green_leaf: np.ndarray, lesion: np.ndarray) -> np.ndarray:
    """Mask lá để đo % diện tích bệnh: vùng xanh ∪ vết bệnh, đóng để nối, lấp lỗ."""
    m = green_leaf | lesion
    m = closing(m, C.LEAF_CLOSE_KSIZE)
    return fill_holes(m)


def hybrid_segment(rgb: np.ndarray, segmenter, *, use_leaf_constraint: bool = False,
                   use_postprocess: bool = True, green_leaf: np.ndarray | None = None) -> dict:
    raw, prob = segmenter.predict(rgb)
    if green_leaf is None:
        green_leaf = leaf_mask(preprocess(rgb, use_clahe=False))
    lesion = refine(raw, green_leaf, use_leaf_constraint=use_leaf_constraint, use_postprocess=use_postprocess)
    return {"lesion": lesion, "raw": raw, "prob": prob,
            "green_leaf": green_leaf, "leaf": leaf_with_lesions(green_leaf, lesion)}
