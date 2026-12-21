"""Phân đoạn bằng xử lý ảnh truyền thống.

Hai tầng:
  1. Tách lá khỏi nền: chỉ số ExG + Otsu + đóng + lấp lỗ + giữ vùng lớn.
  2. Tách vết bệnh trong lá: điểm "không xanh" (a* của Lab) + Otsu, hoặc K-means trên (L, a*, b*).
"""
import numpy as np

from . import config as C
from .kmeans import kmeans
from .morphology import closing, fill_holes, opening, remove_small
from .otsu import otsu_threshold, to_uint8
from .preprocess import excess_green, to_lab


# ---------------------------------------------------------------- tầng 1: lá
def leaf_mask(rgb: np.ndarray) -> np.ndarray:
    """Mask vùng lá (gồm cả vết bệnh nằm trong lá)."""
    exg = to_uint8(excess_green(rgb))
    t = otsu_threshold(exg)
    green = exg > t
    m = closing(green, C.LEAF_CLOSE_KSIZE)   # nối các mảnh lá bị vết bệnh cắt rời
    m = fill_holes(m)                         # vết bệnh nằm trong lá -> thuộc lá
    m = opening(m, 5)
    min_area = int(C.LEAF_MIN_AREA_RATIO * m.size)
    m = remove_small(m, min_area)
    return m if m.any() else np.ones_like(green)  # không tìm được lá -> xét toàn ảnh


# ---------------------------------------------------------- tầng 2: vết bệnh
def lesion_score(rgb: np.ndarray) -> np.ndarray:
    """Bản đồ "mức độ không xanh": a* cao (nâu/đỏ/vàng) và ExG thấp."""
    lab = to_lab(rgb)
    a = lab[..., 1]
    exg = excess_green(rgb)
    return a - 100.0 * exg


def lesion_otsu(rgb: np.ndarray, leaf: np.ndarray | None = None) -> np.ndarray:
    leaf = leaf_mask(rgb) if leaf is None else leaf
    score = to_uint8(lesion_score(rgb), roi=leaf)
    t = otsu_threshold(score, roi=leaf)
    m = (score > t) & leaf
    return _clean(m)


def lesion_kmeans(rgb: np.ndarray, leaf: np.ndarray | None = None,
                  k: int = C.KMEANS_K, seed: int = C.KMEANS_SEED) -> np.ndarray:
    """K-means trên (L/2, a*, b*) của pixel trong lá; cụm có a* xa cụm xanh nhất là vết bệnh."""
    leaf = leaf_mask(rgb) if leaf is None else leaf
    lab = to_lab(rgb)
    feats = np.stack([lab[..., 0] * 0.5, lab[..., 1], lab[..., 2]], axis=-1)[leaf]
    if len(feats) < k:
        return np.zeros(leaf.shape, bool)
    rng = np.random.default_rng(seed)
    sample = feats[rng.choice(len(feats), size=min(20000, len(feats)), replace=False)]
    _, centers = kmeans(sample, k, seed=seed)
    labels = ((feats[:, None, :] - centers[None]) ** 2).sum(axis=2).argmin(axis=1)
    healthy = int(np.argmin(centers[:, 1]))          # cụm xanh nhất (a* nhỏ nhất)
    # cụm vết bệnh: a* lớn hơn cụm khỏe ít nhất 8 đơn vị
    lesion_ids = [j for j in range(k) if j != healthy and centers[j, 1] - centers[healthy, 1] > 8]
    flat = np.isin(labels, lesion_ids)
    m = np.zeros(leaf.shape, bool)
    m[leaf] = flat
    return _clean(m)


def _clean(m: np.ndarray) -> np.ndarray:
    m = opening(m, 3)
    m = closing(m, 5)
    return remove_small(m, C.LESION_MIN_AREA)
