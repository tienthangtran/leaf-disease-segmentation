"""Sinh hình các ca điển hình (results/report/cases.png): mỗi hàng một ảnh test gồm ảnh gốc,
nhãn thật, kết quả Otsu và kết quả hệ thống kết hợp; kèm CSV cho biểu đồ phân tán mức độ bệnh."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.stdout.reconfigure(encoding="utf-8")

import matplotlib.pyplot as plt
import pandas as pd

from src import config as C
from src.ai_model import LesionSegmenter
from src.hybrid import hybrid_segment, leaf_with_lesions
from src.io_utils import read_image, read_mask, resize_max
from src.metrics import seg_metrics
from src.preprocess import preprocess
from src.traditional import leaf_mask, lesion_otsu
from src.visualize import compare_colors, overlay

CASES = [
    ("grape_leaf_spot_101", "Ca tốt – đốm lá nho"),
    ("tomato_mosaic_virus_15", "Lỗi – khảm lá cà chua, bỏ sót"),
    ("tomato_mosaic_virus_194", "Lỗi – khảm lá cà chua, báo thừa"),
    ("grapevine_leafroll_disease_20", "Lỗi – cuốn lá nho"),
]


def main():
    out = C.RESULTS / "report"
    out.mkdir(parents=True, exist_ok=True)
    seg = LesionSegmenter()
    fig, axes = plt.subplots(len(CASES), 4, figsize=(14, 3.4 * len(CASES)))
    for row, (name, label) in zip(axes, CASES):
        d = C.DATA_PROC / "test"
        rgb = resize_max(read_image(d / "images" / f"{name}.jpg"))
        gt = resize_max(read_mask(d / "masks" / f"{name}.png"), is_mask=True)
        green = leaf_mask(preprocess(rgb, use_clahe=False))
        otsu = lesion_otsu(preprocess(rgb), green)
        hyb = hybrid_segment(rgb, seg, green_leaf=green)["lesion"]
        panels = [
            (rgb, label),
            (overlay(rgb, gt, leaf_with_lesions(green, gt)), "Nhãn thật (đỏ)"),
            (compare_colors(otsu, gt), f"Otsu  IoU = {seg_metrics(otsu, gt)['iou']:.2f}"),
            (compare_colors(hyb, gt), f"Kết hợp  IoU = {seg_metrics(hyb, gt)['iou']:.2f}"),
        ]
        for ax, (im, title) in zip(row, panels):
            ax.imshow(im)
            ax.set_title(title, fontsize=12)
            ax.axis("off")
    fig.suptitle("Trắng: đúng   Đỏ: thừa (FP)   Xanh dương: bỏ sót (FN)", fontsize=12, y=0.995)
    fig.tight_layout()
    fig.savefig(out / "cases.png", dpi=110)
    print("->", out / "cases.png")

    t = pd.read_csv(C.RESULTS / "test" / "per_image.csv")
    x = t[t.method == "hybrid"][["name", "disease", "gt_percent", "pred_percent"]].round(1)
    x.to_csv(out / "severity_points.csv", index=False, encoding="utf-8")
    print("->", out / "severity_points.csv", len(x), "dòng")


if __name__ == "__main__":
    main()
