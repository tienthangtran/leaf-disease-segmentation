# Phân đoạn và phân tích vết bệnh trên lá cây
### Kết hợp YOLOv8-seg với các kỹ thuật xử lý ảnh truyền thống
Tiểu luận cuối kỳ học phần Xử lý ảnh — Giảng viên: TS. Phạm Hoàng Việt

Hệ thống nhận một ảnh lá cây, **phân đoạn vết bệnh** bằng YOLOv8-seg, làm sạch mặt nạ bằng hình thái học,
**tách vùng lá** bằng chỉ số độ xanh ExG + ngưỡng Otsu, rồi **phân tích**: số vết bệnh, diện tích từng vết,
% diện tích lá bị bệnh và mức độ bệnh. Kết quả được so sánh với hai phương pháp thuần truyền thống
(Otsu, K-means) trên mask nhãn thật của bộ dữ liệu PlantSeg.

| Chỉ số trên tập test (176 ảnh) | Otsu | K-means | AI thuần | **Kết hợp** |
|---|---|---|---|---|
| IoU | 0,132 | 0,086 | 0,543 | **0,544** |
| Dice | 0,208 | 0,135 | 0,669 | **0,669** |
| Sai số % diện tích bệnh (điểm %) | 41,7 | 22,5 | 8,8 | **8,9** |
| Xếp đúng mức độ bệnh | 18% | 30% | 65% | **66%** |

## Nội dung nộp

| Yêu cầu | Vị trí |
|---|---|
| 1. Báo cáo tiểu luận | `bao_cao/BaoCao_TieuLuan_XLA.docx` (và bản `.pdf`); slide thuyết trình `bao_cao/Slide_ThuyetTrinh.pdf` |
| 2. Mã nguồn + hướng dẫn cài đặt, thực thi | `src/`, `scripts/`, `app.py`, `notebooks/`, `tests/`; hướng dẫn ở các mục bên dưới |
| 3. Bộ dữ liệu thực nghiệm | `data/processed/` (914 ảnh + mask nhãn thật); nguồn và cách sử dụng: `data/README.md` |
| 4. Kết quả thực nghiệm | `results/` (bảng CSV, biểu đồ, ảnh minh họa); video demo `results/demo_video.mp4` |

## Cấu trúc thư mục
```
bao_cao/            Báo cáo (.docx, .pdf), slide thuyết trình (.pdf)
src/                Mã nguồn hệ thống
scripts/            Chuẩn bị dữ liệu, đánh giá, sinh hình
notebooks/          Huấn luyện YOLOv8-seg trên Google Colab
tests/              Kiểm thử đơn vị (pytest)
app.py              Ứng dụng demo (Streamlit)
weights/best.pt     Trọng số YOLOv8n-seg đã huấn luyện
data/               Tập con PlantSeg đã xử lý + mô tả dữ liệu
results/            Kết quả đánh giá, biểu đồ, ảnh minh họa, video demo
```

| Tệp mã nguồn | Chức năng |
|---|---|
| `src/config.py` | Đường dẫn và tham số mặc định |
| `src/io_utils.py` | Đọc/ghi ảnh, mask (hỗ trợ đường dẫn tiếng Việt), resize |
| `src/preprocess.py` | Lọc trung vị, CLAHE trên kênh L, chuyển Lab, chỉ số ExG |
| `src/otsu.py` | Ngưỡng Otsu tự cài đặt bằng NumPy |
| `src/kmeans.py` | K-means++ tự cài đặt bằng NumPy |
| `src/morphology.py` | Mở, đóng, lấp lỗ, thành phần liên thông |
| `src/traditional.py` | Tách lá; phân đoạn vết bệnh bằng Otsu và K-means |
| `src/ai_model.py` | Suy luận YOLOv8-seg |
| `src/hybrid.py` | Pipeline kết hợp (có cờ bật/tắt từng thành phần để so sánh) |
| `src/analysis.py` | Đếm vết, tính % diện tích, xếp mức độ bệnh |
| `src/metrics.py` | IoU, Dice, Precision, Recall, Accuracy, sai số % diện tích |
| `src/visualize.py` | Ảnh chồng màu, ảnh so sánh đúng/thừa/thiếu, lưới ảnh |
| `scripts/prepare_data.py` | Lọc tập con PlantSeg → `data/processed`, `data/yolo` |
| `scripts/evaluate.py` | Chạy mọi phương pháp, xuất CSV, biểu đồ, ảnh minh họa vào `results/` |
| `scripts/make_report_figures.py` | Sinh hình các ca điển hình `results/report/cases.png` |
| `notebooks/train_yolo_colab.ipynb` | Huấn luyện YOLOv8n-seg trên Google Colab (GPU T4) |
| `app.py` | Ứng dụng demo Streamlit |
| `tests/test_core.py` | Kiểm thử: Otsu khớp OpenCV, K-means, chỉ số, pipeline trên ảnh tổng hợp |

## Cài đặt
Yêu cầu: Python 3.10 trở lên (đã chạy với 3.11), Windows/Linux/macOS. Không cần GPU để đánh giá và chạy demo.
```bash
python -m venv .venv
.venv\Scripts\activate            # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
pytest -q                         # 6 kiểm thử phải đạt
```

## Thực thi
Dữ liệu (`data/processed/`) và trọng số (`weights/best.pt`) đã có sẵn, có thể chạy ngay bước 3 và 4.
```bash
# 1. (Không bắt buộc) Sinh lại tập con từ bộ PlantSeg gốc trên Zenodo
python scripts/prepare_data.py --remote

# 2. (Không bắt buộc) Huấn luyện lại YOLOv8-seg: mở notebooks/train_yolo_colab.ipynb trên Google Colab,
#    chọn GPU T4, Run all; đặt best.pt tải về vào weights/

# 3. Đánh giá và so sánh các phương pháp (kết quả ghi vào results/test/)
python scripts/evaluate.py --split test

# 4. Ứng dụng demo: tải ảnh từ data/processed/test/images, có thể tải thêm mask cùng tên
#    trong data/processed/test/masks để tính IoU
streamlit run app.py
```

## Kết quả (`results/`)
| Đường dẫn | Nội dung |
|---|---|
| `test/summary.csv` | IoU, Dice, Precision, Recall, Accuracy, sai số % diện tích, thời gian trung bình theo phương pháp |
| `test/per_image.csv` | Chỉ số từng ảnh, từng phương pháp |
| `test/iou_by_disease.csv`, `test/severity_accuracy.csv` | IoU theo loại bệnh; tỉ lệ xếp đúng mức độ bệnh |
| `test/chart_*.png` | Biểu đồ so sánh IoU/Dice, phân bố IoU, % diện tích ước lượng so với nhãn thật |
| `test/figures/` | Ảnh gốc, nhãn thật, vùng lá và so sánh từng phương pháp (trắng: đúng, đỏ: thừa, xanh dương: thiếu) |
| `val/` | Cùng nội dung trên tập val (dùng để chọn tham số) |
| `train_plots/` | Biểu đồ quá trình huấn luyện YOLOv8-seg (results.csv, đường PR, ma trận nhầm lẫn) |
| `report/cases.png` | Một ca tốt và ba ca lỗi điển hình |
| `app_screens/` | Ảnh chụp giao diện ứng dụng demo |
| `demo_video.mp4` | Video demo có thuyết minh (2 phút 50 giây) |

## Nguồn dữ liệu
Wei T. et al., *PlantSeg: A Large-Scale In-the-wild Dataset for Plant Disease Segmentation*, arXiv:2409.04038, 2024.
Zenodo: https://zenodo.org/records/17719108 — giấy phép CC BY-NC 4.0, chỉ dùng cho mục đích học tập.
