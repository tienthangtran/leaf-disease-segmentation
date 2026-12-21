"""Đọc/ghi ảnh và mask. Dùng imdecode/imencode để đọc được đường dẫn có dấu tiếng Việt trên Windows."""
from pathlib import Path

import cv2
import numpy as np

from .config import MAX_SIDE


def read_image(path) -> np.ndarray:
    """Trả về ảnh RGB uint8."""
    data = np.fromfile(str(path), dtype=np.uint8)
    bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def read_mask(path) -> np.ndarray:
    """Trả về mask nhị phân bool (pixel > 0 là vết bệnh)."""
    data = np.fromfile(str(path), dtype=np.uint8)
    m = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
    if m is None:
        raise FileNotFoundError(path)
    return m > 0


def write_image(path, rgb: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(path.suffix or ".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    if ok:
        buf.tofile(str(path))


def write_mask(path, mask: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".png", mask.astype(np.uint8) * 255)
    if ok:
        buf.tofile(str(path))


def resize_max(img: np.ndarray, max_side: int = MAX_SIDE, is_mask: bool = False) -> np.ndarray:
    h, w = img.shape[:2]
    s = max_side / max(h, w)
    if s >= 1:
        return img
    size = (round(w * s), round(h * s))
    if is_mask:
        return cv2.resize(img.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0
    return cv2.resize(img, size, interpolation=cv2.INTER_AREA)
