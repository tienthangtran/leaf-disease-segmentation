"""Kiểm thử đơn vị: thuật toán tự cài đặt phải khớp OpenCV/lý thuyết.  Chạy: pytest -q"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

from src.analysis import analyze, severity_label
from src.kmeans import kmeans
from src.metrics import seg_metrics
from src.otsu import otsu_threshold
from src.traditional import leaf_mask, lesion_kmeans, lesion_otsu


def test_otsu_matches_opencv():
    rng = np.random.default_rng(0)
    for _ in range(20):
        img = np.concatenate([rng.normal(rng.uniform(30, 100), 12, 5000),
                              rng.normal(rng.uniform(140, 220), 15, 5000)]).clip(0, 255).astype(np.uint8)
        t_cv, _ = cv2.threshold(img.reshape(100, 100), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        assert abs(otsu_threshold(img) - t_cv) <= 1


def test_kmeans_separates_clusters():
    rng = np.random.default_rng(1)
    X = np.vstack([rng.normal(0, .3, (200, 2)), rng.normal(5, .3, (200, 2))])
    labels, centers = kmeans(X, 2, seed=0)
    assert len(set(labels[:200])) == 1 and len(set(labels[200:])) == 1
    assert labels[0] != labels[-1]


def test_metrics():
    a = np.zeros((10, 10), bool); a[:5] = True
    b = np.zeros((10, 10), bool); b[:, :5] = True
    m = seg_metrics(a, b)
    assert abs(m["iou"] - 25 / 75) < 1e-6 and abs(m["dice"] - 0.5) < 1e-6
    assert seg_metrics(a, a)["iou"] > 0.999
    e = np.zeros((4, 4), bool)
    assert seg_metrics(e, e)["iou"] == 1.0


def _synthetic_leaf():
    """Ảnh tổng hợp: nền xám, lá elip xanh, 2 đốm nâu."""
    img = np.full((200, 300, 3), 170, np.uint8)
    cv2.ellipse(img, (150, 100), (120, 70), 0, 0, 360, (60, 150, 50), -1)
    gt = np.zeros((200, 300), np.uint8)
    for c in [(110, 90), (190, 115)]:
        cv2.circle(img, c, 15, (140, 90, 40), -1)
        cv2.circle(gt, c, 15, 1, -1)
    return img, gt > 0


def test_pipeline_on_synthetic_leaf():
    img, gt = _synthetic_leaf()
    leaf = leaf_mask(img)
    assert leaf[100, 150] and not leaf[5, 5]
    assert leaf[90, 110], "vết bệnh nằm trong lá phải thuộc mask lá"
    for fn in (lesion_otsu, lesion_kmeans):
        pred = fn(img, leaf)
        assert seg_metrics(pred, gt)["iou"] > 0.8, fn.__name__
    a = analyze(gt, leaf)
    assert a["num_lesions"] == 2


def test_severity():
    assert severity_label(0.5) == "Khỏe / rất nhẹ"
    assert severity_label(30) == "Nặng"
    assert severity_label(100) == "Rất nặng"


def test_leaf_component_filter_keeps_partial_lesions():
    from src.hybrid import leaf_component_filter
    leaf = np.zeros((100, 100), bool); leaf[:, :50] = True
    m = np.zeros((100, 100), bool)
    m[10:20, 40:60] = True      # vết nằm vắt qua mép lá -> giữ NGUYÊN VẸN
    m[70:80, 80:90] = True      # vết hoàn toàn ngoài lá -> bỏ
    out = leaf_component_filter(m, leaf)
    assert out[10:20, 40:60].all() and not out[70:80, 80:90].any()
