"""Mô hình AI phân đoạn vết bệnh: YOLOv8-seg (Ultralytics), huấn luyện trên Colab (notebooks/)."""
from pathlib import Path

import numpy as np

from . import config as C


class LesionSegmenter:
    def __init__(self, weights: str | Path = C.WEIGHTS / "best.pt", conf: float = C.YOLO_CONF,
                 imgsz: int = C.YOLO_IMGSZ, device: str = "cpu"):
        from ultralytics import YOLO  # import muộn để phần truyền thống chạy được khi chưa cài torch
        weights = Path(weights)
        if not weights.exists():
            raise FileNotFoundError(
                f"Không thấy trọng số {weights}. Huấn luyện bằng notebooks/train_yolo_colab.ipynb "
                "rồi đặt best.pt vào thư mục weights/.")
        self.model = YOLO(str(weights))
        self.conf, self.imgsz, self.device = conf, imgsz, device

    def predict(self, rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Trả về (mask hợp các instance, xác suất cao nhất theo pixel ~ conf của instance)."""
        bgr = np.ascontiguousarray(rgb[..., ::-1])
        r = self.model.predict(bgr, conf=self.conf, imgsz=self.imgsz, device=self.device,
                               retina_masks=True, verbose=False)[0]
        h, w = rgb.shape[:2]
        mask = np.zeros((h, w), bool)
        prob = np.zeros((h, w), np.float32)
        if r.masks is None:
            return mask, prob
        masks = r.masks.data.cpu().numpy() > 0.5          # (n, h, w) ở kích thước gốc nhờ retina_masks
        confs = r.boxes.conf.cpu().numpy()
        for m, c in zip(masks, confs):
            m = m[:h, :w]
            mask |= m
            prob = np.where(m, np.maximum(prob, c), prob)
        return mask, prob
