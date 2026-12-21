"""Chỉ số đánh giá phân đoạn so với mask nhãn thật (ground truth) của PlantSeg."""
import numpy as np


def confusion(pred: np.ndarray, gt: np.ndarray):
    pred, gt = pred.astype(bool), gt.astype(bool)
    tp = int((pred & gt).sum())
    fp = int((pred & ~gt).sum())
    fn = int((~pred & gt).sum())
    tn = int((~pred & ~gt).sum())
    return tp, fp, fn, tn


def seg_metrics(pred: np.ndarray, gt: np.ndarray) -> dict:
    tp, fp, fn, tn = confusion(pred, gt)
    eps = 1e-9
    # Cả pred và gt đều rỗng -> dự đoán đúng hoàn toàn
    empty = tp + fp + fn == 0
    return {
        "iou": 1.0 if empty else tp / (tp + fp + fn + eps),
        "dice": 1.0 if empty else 2 * tp / (2 * tp + fp + fn + eps),
        "precision": 1.0 if tp + fp == 0 and fn == 0 else tp / (tp + fp + eps),
        "recall": 1.0 if tp + fn == 0 else tp / (tp + fn + eps),
        "accuracy": (tp + tn) / (tp + fp + fn + tn + eps),
    }


def area_error(pred: np.ndarray, gt: np.ndarray, leaf: np.ndarray) -> float:
    """Sai số tuyệt đối của % diện tích bệnh so với nhãn thật (đơn vị: điểm phần trăm)."""
    la = max(int(leaf.sum()), 1)
    return abs(100.0 * (pred & leaf).sum() / la - 100.0 * (gt & leaf).sum() / la)
