"""Cấu hình chung: đường dẫn và tham số mặc định của toàn bộ hệ thống."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DATA_RAW = ROOT / "data" / "raw"            # PlantSeg gốc sau khi giải nén
DATA_PROC = ROOT / "data" / "processed"     # tập con đã lọc: images/, masks/ theo split
DATA_YOLO = ROOT / "data" / "yolo"          # cùng tập con, định dạng YOLO-seg để huấn luyện
WEIGHTS = ROOT / "weights"                  # trọng số YOLOv8-seg đã huấn luyện (best.pt)
RESULTS = ROOT / "results"                  # CSV, hình, biểu đồ

# Kích thước cạnh dài sau khi resize (giảm thời gian chạy, giữ tỉ lệ)
MAX_SIDE = 640

# Tiền xử lý
CLAHE_CLIP = 2.0
CLAHE_TILE = 8
DENOISE_KSIZE = 5          # median blur

# Tách lá (truyền thống)
LEAF_CLOSE_KSIZE = 15      # đóng để nối vùng lá bị vết bệnh cắt rời
LEAF_MIN_AREA_RATIO = 0.01 # bỏ thành phần lá nhỏ hơn 1% ảnh

# Tách vết bệnh (truyền thống)
KMEANS_K = 3
KMEANS_SEED = 0
LESION_MIN_AREA = 30       # px, bỏ vết quá nhỏ (nhiễu)

# Kết hợp: giữ vết AI nếu >= 10% diện tích của nó nằm trong mask lá
LEAF_OVERLAP_MIN = 0.10

# AI
YOLO_CONF = 0.15          # chọn trên tập val (quét 0,05–0,5; IoU cao nhất tại 0,15)
YOLO_IMGSZ = 640

# Thang mức độ bệnh theo % diện tích lá bị bệnh (Bảng 4.1 trong báo cáo)
SEVERITY_LEVELS = [
    (1.0, "Khỏe / rất nhẹ"),
    (10.0, "Nhẹ"),
    (25.0, "Trung bình"),
    (50.0, "Nặng"),
    (100.1, "Rất nặng"),
]
