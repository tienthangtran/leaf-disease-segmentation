"""Hình thái học và thành phần liên thông (Chương 5 bài giảng)."""
import cv2
import numpy as np
from scipy import ndimage as ndi


def disk(ksize: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))


def opening(mask: np.ndarray, ksize: int = 3) -> np.ndarray:
    return cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, disk(ksize)) > 0


def closing(mask: np.ndarray, ksize: int = 3) -> np.ndarray:
    return cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, disk(ksize)) > 0


def fill_holes(mask: np.ndarray) -> np.ndarray:
    return ndi.binary_fill_holes(mask)


def remove_small(mask: np.ndarray, min_area: int) -> np.ndarray:
    """Bỏ các thành phần liên thông (8 hướng) có diện tích < min_area."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    keep = np.zeros(n, dtype=bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_area
    return keep[labels]


def components(mask: np.ndarray, min_area: int = 1):
    """Trả về danh sách (diện tích, bbox x,y,w,h) của từng vùng liên thông."""
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    out = []
    for i in range(1, n):
        x, y, w, h, a = stats[i]
        if a >= min_area:
            out.append((int(a), (int(x), int(y), int(w), int(h))))
    return out
