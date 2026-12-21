"""Phân tích đối tượng sau phân đoạn: đếm vết bệnh, đo diện tích, xếp mức độ (Chương 7 bài giảng)."""
import numpy as np

from . import config as C
from .morphology import components


def severity_label(percent: float) -> str:
    for upper, name in C.SEVERITY_LEVELS:
        if percent < upper:
            return name
    return C.SEVERITY_LEVELS[-1][1]


def analyze(lesion: np.ndarray, leaf: np.ndarray) -> dict:
    lesion_in_leaf = lesion & leaf if leaf is not None else lesion
    leaf_area = int(leaf.sum()) if leaf is not None else lesion.size
    lesion_area = int(lesion_in_leaf.sum())
    comps = components(lesion_in_leaf, C.LESION_MIN_AREA)
    areas = [a for a, _ in comps]
    pct = 100.0 * lesion_area / max(leaf_area, 1)
    return {
        "num_lesions": len(comps),
        "lesion_area_px": lesion_area,
        "leaf_area_px": leaf_area,
        "lesion_percent": round(pct, 2),
        "severity": severity_label(pct),
        "mean_lesion_area": round(float(np.mean(areas)), 1) if areas else 0.0,
        "max_lesion_area": max(areas) if areas else 0,
        "boxes": [b for _, b in comps],
    }
