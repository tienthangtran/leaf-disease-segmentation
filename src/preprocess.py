"""Tiền xử lý ảnh (Chương 2, 3 bài giảng): khử nhiễu, cân bằng sáng CLAHE, chuyển không gian màu."""
import cv2
import numpy as np

from .config import CLAHE_CLIP, CLAHE_TILE, DENOISE_KSIZE


def denoise(rgb: np.ndarray, ksize: int = DENOISE_KSIZE) -> np.ndarray:
    """Lọc trung vị: khử nhiễu muối tiêu mà vẫn giữ biên vết bệnh."""
    return cv2.medianBlur(rgb, ksize)


def clahe_lab(rgb: np.ndarray, clip: float = CLAHE_CLIP, tile: int = CLAHE_TILE) -> np.ndarray:
    """CLAHE chỉ trên kênh L của Lab: cân bằng sáng cục bộ, không làm lệch màu vết bệnh."""
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=(tile, tile))
    lab[..., 0] = clahe.apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def preprocess(rgb: np.ndarray, use_clahe: bool = True, use_denoise: bool = True) -> np.ndarray:
    out = rgb
    if use_denoise:
        out = denoise(out)
    if use_clahe:
        out = clahe_lab(out)
    return out


def to_lab(rgb: np.ndarray) -> np.ndarray:
    """Lab dạng float: L trong [0,100], a,b trong khoảng [-128,127]."""
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    lab[..., 0] *= 100.0 / 255.0
    lab[..., 1:] -= 128.0
    return lab


def excess_green(rgb: np.ndarray) -> np.ndarray:
    """Chỉ số ExG = 2g - r - b trên màu chuẩn hóa (r+g+b=1). Lá xanh có ExG cao."""
    f = rgb.astype(np.float32)
    s = f.sum(axis=2) + 1e-6
    r, g, b = f[..., 0] / s, f[..., 1] / s, f[..., 2] / s
    return 2 * g - r - b
