"""Ngưỡng Otsu tự cài đặt bằng NumPy (Chương 6 bài giảng). So sánh với cv2.threshold trong tests/."""
import numpy as np


def to_uint8(x: np.ndarray, roi: np.ndarray | None = None) -> np.ndarray:
    """Co giãn tuyến tính một bản đồ số thực về [0,255] (min/max lấy trong ROI nếu có)."""
    v = x[roi] if roi is not None and roi.any() else x
    lo, hi = float(v.min()), float(v.max())
    if hi - lo < 1e-9:
        return np.zeros(x.shape, np.uint8)
    return np.clip((x - lo) / (hi - lo) * 255.0, 0, 255).astype(np.uint8)


def otsu_threshold(gray: np.ndarray, roi: np.ndarray | None = None) -> int:
    """Tìm ngưỡng t cực đại phương sai giữa lớp sigma_B^2(t). Chỉ xét pixel trong roi nếu có.

    Quy ước giống OpenCV: lớp 1 gồm pixel <= t, lớp 2 gồm pixel > t.
    """
    vals = gray[roi] if roi is not None else gray.ravel()
    hist = np.bincount(vals.astype(np.uint8).ravel(), minlength=256).astype(np.float64)
    total = hist.sum()
    if total == 0:
        return 127
    p = hist / total
    omega = np.cumsum(p)                 # xác suất lớp 1
    mu = np.cumsum(p * np.arange(256))   # mômen bậc 1 tích lũy
    mu_t = mu[-1]
    denom = omega * (1.0 - omega)
    with np.errstate(divide="ignore", invalid="ignore"):
        sigma_b2 = (mu_t * omega - mu) ** 2 / denom
    sigma_b2[denom == 0] = 0
    return int(np.argmax(sigma_b2))


def otsu_curve(gray: np.ndarray, roi: np.ndarray | None = None) -> np.ndarray:
    """Đường cong sigma_B^2(t) để vẽ minh họa trong báo cáo."""
    vals = gray[roi] if roi is not None else gray.ravel()
    p = np.bincount(vals.astype(np.uint8).ravel(), minlength=256) / max(vals.size, 1)
    omega, mu = np.cumsum(p), np.cumsum(p * np.arange(256))
    denom = omega * (1 - omega)
    with np.errstate(divide="ignore", invalid="ignore"):
        s = (mu[-1] * omega - mu) ** 2 / denom
    s[denom == 0] = 0
    return s
