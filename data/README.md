# Bộ dữ liệu thực nghiệm

## Nguồn
**PlantSeg** — bộ dữ liệu phân đoạn bệnh cây trồng chụp trong điều kiện thực tế.
- Bài báo: Wei T. et al., *PlantSeg: A Large-Scale In-the-wild Dataset for Plant Disease Segmentation*, arXiv:2409.04038 (2024).
- Tải về: Zenodo, bản v7 — https://zenodo.org/records/17719108 (`plantseg.zip`, 1,1 GB)
- Mã nguồn tham chiếu: https://github.com/tqwei05/PlantSeg
- Giấy phép: **CC BY-NC 4.0** (một số ảnh CC0) — được dùng cho mục đích học tập, phi thương mại; phải trích dẫn nguồn.

## Cấu trúc gốc
```
plantseg/
  Metadata.csv                  Name, Index, Plant, Disease, Resolution, Label file, Mask ratio, URL, License, Split
  images/{train,val,test}/*.jpg       7.774 ảnh (5.367 / 846 / 1.561)
  annotations/{train,val,test}/*.png  mask cùng tên: pixel > 0 là vùng bệnh
  annotation_{train,val,test}.json    nhãn dạng COCO (không dùng)
```
34 loài cây, 115 loại bệnh. Mask do người gán nhãn (LabelMe) và được chuyên gia bệnh học thực vật kiểm tra.

## Cách sử dụng
1. **Chọn tập con**: các bệnh trên **lá** của Cà chua, Nho, Khoai tây (mặc định trong `scripts/prepare_data.py`);
   loại các bệnh trên quả/thân/bông (danh sách `NON_LEAF` trong script) và loại **sương mai nho
   (grape downy mildew)** vì phần lớn ảnh của bệnh này chụp chùm quả chứ không phải lá (`DEFAULT_EXCLUDE`).
2. **Giữ nguyên cách chia train/val/test của tác giả** (cột `Split`) để kết quả so sánh được với công bố gốc.
3. **Gộp mọi loại bệnh thành 1 lớp "vết bệnh"** (mask nhị phân): bài toán là *tìm vết bệnh ở đâu và chiếm bao nhiêu*,
   không phải phân loại bệnh.
4. **Resize** cạnh dài về 640 px (mask dùng nội suy láng giềng gần nhất để không sinh nhãn sai).
5. Sinh 2 định dạng:
   - `processed/{split}/images|masks` + `processed/meta.csv` — dùng để **đánh giá** (IoU, Dice, ...).
   - `yolo/` + `yolo.zip` — nhãn đa giác YOLO-seg (từ contour của mask) — dùng để **huấn luyện** trên Colab.

## Tập con kèm theo (`data/processed/`)
914 ảnh lá của 11 loại bệnh trên cà chua, khoai tây và nho, đã resize cạnh dài 640 px:
**train 635 / val 103 / test 176** ảnh. Mỗi split gồm `images/*.jpg` và `masks/*.png`
(mask nhị phân 0/255 cùng tên ảnh). `meta.csv` ghi loài cây, loại bệnh, kích thước, tỉ lệ vùng bệnh,
giấy phép và URL gốc của từng ảnh. Thư mục này đủ để chạy đánh giá (`scripts/evaluate.py`) và demo;
có thể sinh lại từ bộ gốc bằng `python scripts/prepare_data.py --remote`.

Mục đích từng split:
| Split | Dùng cho |
|---|---|
| train | huấn luyện YOLOv8-seg |
| val | chọn epoch tốt nhất, chỉnh ngưỡng tin cậy, chỉnh tham số phương pháp truyền thống |
| test | **chỉ dùng một lần** để báo cáo kết quả cuối cùng |

## Hạn chế
- PlantSeg **chỉ có mask vết bệnh, không có mask lá** → độ chính xác của bước tách lá chỉ đánh giá định tính.
- Ảnh thu thập từ Internet: độ phân giải, nền, ánh sáng rất khác nhau; một số ảnh có nhiều lá hoặc có cả quả.
- Mask vẽ bằng đa giác nên biên vết bệnh nhỏ có thể không khít tuyệt đối.
