"""Vẽ ảnh minh họa: ảnh chồng màu, ảnh so sánh với nhãn thật, lưới ảnh."""
import cv2
import numpy as np


def overlay(rgb: np.ndarray, lesion: np.ndarray, leaf: np.ndarray | None = None,
            boxes=None, alpha: float = 0.45) -> np.ndarray:
    """Lá viền xanh lá, vết bệnh tô đỏ, khung vết bệnh màu vàng."""
    out = rgb.copy()
    red = np.zeros_like(out)
    red[..., 0] = 255
    out[lesion] = (out[lesion] * (1 - alpha) + red[lesion] * alpha).astype(np.uint8)
    if leaf is not None:
        cnts, _ = cv2.findContours(leaf.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, cnts, -1, (0, 255, 0), 2)
    for x, y, w, h in boxes or []:
        cv2.rectangle(out, (x, y), (x + w, y + h), (255, 220, 0), 1)
    return out


def compare_colors(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    """Ảnh so sánh: TP trắng, FP đỏ, FN xanh dương, TN đen."""
    out = np.zeros(pred.shape + (3,), np.uint8)
    out[pred & gt] = (255, 255, 255)
    out[pred & ~gt] = (255, 0, 0)
    out[~pred & gt] = (0, 0, 255)
    return out


def grid(images: list[np.ndarray], titles: list[str], cols: int = 3, path=None):
    import matplotlib.pyplot as plt
    rows = (len(images) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 4 * rows))
    for ax in np.atleast_1d(axes).ravel():
        ax.axis("off")
    for ax, im, t in zip(np.atleast_1d(axes).ravel(), images, titles):
        ax.imshow(im if im.ndim == 3 else im, cmap=None if im.ndim == 3 else "gray")
        ax.set_title(t, fontsize=10)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=150)
        plt.close(fig)
    return fig
