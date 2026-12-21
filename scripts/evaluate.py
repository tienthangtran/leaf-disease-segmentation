"""Chạy tất cả phương pháp trên một split của tập con đã chuẩn bị, ghi CSV + biểu đồ + ảnh minh họa.

Phương pháp:
  otsu         : truyền thống, tách lá + Otsu trên điểm "không xanh"
  kmeans       : truyền thống, tách lá + K-means Lab
  ai               : YOLOv8-seg thuần (không xử lý gì thêm)
  hybrid           : AI + hậu xử lý hình thái; mask lá = vùng xanh ∪ vết bệnh   (đề xuất)
  hybrid_leaffilter: thí nghiệm so sánh, thêm bước lọc dự đoán AI bằng mask lá truyền thống

% diện tích bệnh của mỗi phương pháp = vết bệnh / mask lá do chính phương pháp đó tạo ra;
% "thật" = nhãn thật / (vùng xanh ∪ nhãn thật).

Ví dụ:
  python scripts/evaluate.py --split test
  python scripts/evaluate.py --split test --limit 50 --no-ai      # khi chưa có best.pt
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import pandas as pd
from tqdm import tqdm

from src import config as C
from src.analysis import analyze
from src.io_utils import read_image, read_mask, resize_max, write_image
from src.hybrid import leaf_with_lesions, refine
from src.metrics import seg_metrics
from src.preprocess import preprocess
from src.traditional import leaf_mask, lesion_kmeans, lesion_otsu
from src.visualize import compare_colors, grid, overlay


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--limit", type=int, default=0, help="chỉ chạy N ảnh đầu (0 = tất cả)")
    ap.add_argument("--no-ai", action="store_true", help="chỉ chạy phương pháp truyền thống")
    ap.add_argument("--weights", default=str(C.WEIGHTS / "best.pt"))
    ap.add_argument("--n-figs", type=int, default=12, help="số ảnh minh họa lưu lại")
    ap.add_argument("--conf", type=float, default=C.YOLO_CONF, help="ngưỡng tin cậy YOLO (chỉnh trên val)")
    args = ap.parse_args()

    split_dir = C.DATA_PROC / args.split
    images = sorted((split_dir / "images").glob("*.jpg"))
    if args.limit:
        images = images[: args.limit]
    if not images:
        sys.exit(f"Không có ảnh trong {split_dir}. Chạy scripts/prepare_data.py trước.")
    meta = pd.read_csv(C.DATA_PROC / "meta.csv").set_index("name") if (C.DATA_PROC / "meta.csv").exists() else None

    seg = None
    if not args.no_ai:
        from src.ai_model import LesionSegmenter
        seg = LesionSegmenter(args.weights, conf=args.conf)

    out_dir = C.RESULTS / args.split
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    rows = []

    for i, p in enumerate(tqdm(images, desc=f"Đánh giá {args.split}")):
        rgb = resize_max(read_image(p))
        gt = resize_max(read_mask(split_dir / "masks" / (p.stem + ".png")), is_mask=True)
        pre = preprocess(rgb)                       # median + CLAHE cho nhánh truyền thống

        t0 = time.perf_counter()
        leaf = leaf_mask(preprocess(rgb, use_clahe=False))
        t_leaf = time.perf_counter() - t0

        preds, times = {}, {}
        t0 = time.perf_counter(); preds["otsu"] = lesion_otsu(pre, leaf); times["otsu"] = time.perf_counter() - t0 + t_leaf
        t0 = time.perf_counter(); preds["kmeans"] = lesion_kmeans(pre, leaf); times["kmeans"] = time.perf_counter() - t0 + t_leaf

        if seg is not None:
            t0 = time.perf_counter(); raw, _ = seg.predict(rgb); times["ai"] = time.perf_counter() - t0
            t0 = time.perf_counter(); preds["hybrid"] = refine(raw)
            times["hybrid"] = times["ai"] + t_leaf + time.perf_counter() - t0
            preds["ai"] = raw
            preds["hybrid_leaffilter"] = refine(raw, leaf, use_leaf_constraint=True)

        info = {"name": p.stem}
        if meta is not None and p.stem in meta.index:
            info.update(plant=meta.loc[p.stem, "plant"], disease=meta.loc[p.stem, "disease"])
        gt_a = analyze(gt, leaf_with_lesions(leaf, gt))
        for method, m in preds.items():
            a = analyze(m, leaf_with_lesions(leaf, m))
            r = {**info, "method": method, **seg_metrics(m, gt), "time_s": times.get(method, np.nan),
                 "gt_percent": gt_a["lesion_percent"], "pred_percent": a["lesion_percent"],
                 "area_err_pp": abs(a["lesion_percent"] - gt_a["lesion_percent"]),
                 "gt_num_lesions": gt_a["num_lesions"], "num_lesions": a["num_lesions"],
                 "gt_severity": gt_a["severity"], "severity": a["severity"]}
            rows.append(r)

        if i < args.n_figs:
            ims = [rgb, overlay(rgb, gt, leaf_with_lesions(leaf, gt)), leaf.astype(np.uint8) * 255]
            titles = ["Ảnh gốc", "Nhãn thật (đỏ) + lá (viền xanh)", "Vùng xanh (ExG + Otsu)"]
            for method in ["otsu", "kmeans", "ai", "hybrid"]:
                if method in preds:
                    s = seg_metrics(preds[method], gt)
                    ims.append(compare_colors(preds[method], gt))
                    titles.append(f"{method}  IoU={s['iou']:.2f}")
            grid(ims, titles, cols=4, path=fig_dir / f"{p.stem}.png")
            if "hybrid" in preds:
                hl = leaf_with_lesions(leaf, preds["hybrid"])
                a = analyze(preds["hybrid"], hl)
                write_image(fig_dir / f"{p.stem}_overlay.png", overlay(rgb, preds["hybrid"], hl, a["boxes"]))

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "per_image.csv", index=False, encoding="utf-8-sig")
    summary = df.groupby("method")[["iou", "dice", "precision", "recall", "accuracy", "area_err_pp", "time_s"]].mean()
    summary.to_csv(out_dir / "summary.csv", encoding="utf-8-sig")
    print("\nTRUNG BÌNH THEO PHƯƠNG PHÁP\n", summary.round(4).to_string())
    df["severity_ok"] = df.severity == df.gt_severity
    sev = df.groupby("method").severity_ok.mean().rename("severity_acc")
    sev.to_csv(out_dir / "severity_accuracy.csv", encoding="utf-8-sig")
    print("\nĐỘ CHÍNH XÁC XẾP MỨC ĐỘ BỆNH\n", sev.round(4).to_string())
    if "disease" in df:
        by_d = df.pivot_table(index="disease", columns="method", values="iou", aggfunc="mean")
        by_d.to_csv(out_dir / "iou_by_disease.csv", encoding="utf-8-sig")
    plot_summary(df, out_dir)
    print(f"\nĐã ghi kết quả vào {out_dir}")


def plot_summary(df: pd.DataFrame, out_dir: Path):
    import matplotlib.pyplot as plt
    order = [m for m in ["otsu", "kmeans", "hybrid_leaffilter", "ai", "hybrid"] if m in set(df.method)]

    fig, ax = plt.subplots(figsize=(8, 4))
    s = df.groupby("method")[["iou", "dice"]].mean().loc[order]
    s.plot.bar(ax=ax, rot=20)
    ax.set_ylabel("Giá trị trung bình"); ax.set_title("So sánh các phương pháp (IoU, Dice)")
    ax.set_ylim(0, 1); ax.grid(axis="y", alpha=.3)
    fig.tight_layout(); fig.savefig(out_dir / "chart_iou_dice.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.boxplot([df[df.method == m].iou for m in order], tick_labels=order)
    ax.set_ylabel("IoU từng ảnh"); ax.set_title("Phân bố IoU theo phương pháp"); ax.grid(axis="y", alpha=.3)
    fig.tight_layout(); fig.savefig(out_dir / "chart_iou_box.png", dpi=150); plt.close(fig)

    best = "hybrid" if "hybrid" in order else order[-1]
    d = df[df.method == best]
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(d.gt_percent, d.pred_percent, s=12, alpha=.6)
    lim = max(d.gt_percent.max(), d.pred_percent.max(), 1)
    ax.plot([0, lim], [0, lim], "k--", lw=1)
    ax.set_xlabel("% diện tích bệnh (nhãn thật)"); ax.set_ylabel(f"% diện tích bệnh ({best})")
    ax.set_title("Ước lượng mức độ bệnh"); fig.tight_layout()
    fig.savefig(out_dir / "chart_severity_scatter.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    main()
