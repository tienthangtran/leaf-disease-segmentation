"""Lọc tập con PlantSeg và chuyển sang 2 định dạng:
  data/processed/{train,val,test}/images/*.jpg + masks/*.png   (mask nhị phân 0/255, dùng để đánh giá)
  data/yolo/images/{split}/*.jpg + labels/{split}/*.txt + data.yaml (huấn luyện YOLOv8-seg)
  data/yolo.zip                                                 (bản nén của data/yolo)

Nguồn dữ liệu (chọn một):
  --zip data/raw/plantseg.zip   đọc từ file zip đã tải về (mặc định)
  --remote                      đọc thẳng từ Zenodo bằng HTTP Range, chỉ tải các ảnh thuộc tập con

Ví dụ:
  python scripts/prepare_data.py --remote
  python scripts/prepare_data.py --plants Tomato Grape Potato
  python scripts/prepare_data.py --diseases "tomato early blight" "tomato late blight"
  python scripts/prepare_data.py --list          # in danh sách loài/bệnh rồi thoát
"""
import argparse
import io
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.stdout.reconfigure(encoding="utf-8")

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from src import config as C

ZENODO_URL = "https://zenodo.org/records/17719108/files/plantseg.zip?download=1"
SPLIT_MAP = {"Training": "train", "Validation": "val", "Test": "test"}
DEFAULT_PLANTS = ["Tomato", "Grape", "Potato"]
# Bệnh không nằm trên lá (quả, bông, thân) -> loại khỏi bài toán "bệnh trên lá"
NON_LEAF = ["fruit rot", "brown rot", "blossom end rot", "head scab", "loose smut", "corn smut",
            "berry blotch", "mummy berry", "cavity spot", "cigar end rot", "black rot", "sheath blight"]
# Bệnh có nhiều ảnh chụp quả thay vì lá (kiểm tra bằng mắt) -> loại mặc định, dùng --exclude để đổi
DEFAULT_EXCLUDE = ["grape downy mildew"]


def http_get(url: str, start: int, end: int, tries: int = 10) -> bytes:
    """GET một khoảng byte; gặp 429/lỗi mạng thì chờ (theo Retry-After nếu có) rồi thử lại."""
    import time
    import urllib.error
    req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
    for attempt in range(tries):
        try:
            return urllib.request.urlopen(req, timeout=120).read()
        except Exception as ex:
            if attempt == tries - 1:
                raise
            wait = min(60, 2 ** attempt)
            if isinstance(ex, urllib.error.HTTPError) and ex.headers.get("Retry-After", "").isdigit():
                wait = int(ex.headers["Retry-After"]) + 1
            time.sleep(wait)


class HttpRangeFile(io.RawIOBase):
    """File-like đọc ngẫu nhiên qua HTTP Range để zipfile chỉ tải phần cần thiết."""

    def __init__(self, url):
        r = urllib.request.urlopen(urllib.request.Request(url, method="HEAD"))
        self.url, self.size, self.pos = r.geturl(), int(r.headers["Content-Length"]), 0

    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.size + off
        return self.pos

    def readinto(self, b):
        n = min(len(b), self.size - self.pos)
        if n <= 0:
            return 0
        data = http_get(self.url, self.pos, self.pos + n - 1)
        b[: len(data)] = data
        self.pos += len(data)
        return len(data)


def fetch_member(url: str, info: zipfile.ZipInfo) -> bytes:
    """Tải một file trong zip từ xa bằng 1 request Range rồi giải nén tại chỗ."""
    start = info.header_offset
    end = start + 30 + len(info.filename.encode()) + 1024 + info.compress_size
    buf = http_get(url, start, end)
    n, e = int.from_bytes(buf[26:28], "little"), int.from_bytes(buf[28:30], "little")
    data = buf[30 + n + e: 30 + n + e + info.compress_size]
    if info.compress_type == zipfile.ZIP_STORED:
        return data
    if info.compress_type == zipfile.ZIP_DEFLATED:
        import zlib
        return zlib.decompress(data, -15)
    raise ValueError(f"Kiểu nén không hỗ trợ: {info.compress_type}")


def open_zip(args) -> zipfile.ZipFile:
    if args.remote:
        print("Đọc trực tiếp từ Zenodo (chỉ tải các file cần) ...")
        f = HttpRangeFile(ZENODO_URL)
        z = zipfile.ZipFile(io.BufferedReader(f, buffer_size=1 << 16))
        z.remote_url = f.url
        return z
    zp = Path(args.zip)
    if not zp.exists():
        sys.exit(f"Không thấy {zp}. Tải từ {ZENODO_URL} hoặc dùng --remote.")
    return zipfile.ZipFile(zp)


def decode(data: bytes, flag) -> np.ndarray:
    return cv2.imdecode(np.frombuffer(data, np.uint8), flag)


def resize_pair(img, mask, max_side):
    h, w = img.shape[:2]
    s = max_side / max(h, w)
    if s < 1:
        size = (round(w * s), round(h * s))
        img = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
        mask = cv2.resize(mask, size, interpolation=cv2.INTER_NEAREST)
    return img, mask


def mask_to_yolo(mask: np.ndarray, min_area: int = 20) -> list[str]:
    """Mask nhị phân -> các dòng YOLO-seg: 'cls x1 y1 x2 y2 ...' (tọa độ chuẩn hóa)."""
    h, w = mask.shape
    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    lines = []
    for c in cnts:
        if cv2.contourArea(c) < min_area or len(c) < 3:
            continue
        c = cv2.approxPolyDP(c, 1.0, True).reshape(-1, 2)
        if len(c) < 3:
            continue
        pts = " ".join(f"{x / w:.5f} {y / h:.5f}" for x, y in c)
        lines.append(f"0 {pts}")
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", default=str(C.DATA_RAW / "plantseg.zip"))
    ap.add_argument("--remote", action="store_true")
    ap.add_argument("--plants", nargs="*", default=DEFAULT_PLANTS)
    ap.add_argument("--diseases", nargs="*", default=None, help="ghi đè --plants nếu có")
    ap.add_argument("--keep-non-leaf", action="store_true", help="giữ cả bệnh trên quả/thân")
    ap.add_argument("--exclude", nargs="*", default=DEFAULT_EXCLUDE, help='bỏ thêm bệnh, vd: --exclude "grape downy mildew"')
    ap.add_argument("--max-side", type=int, default=C.MAX_SIDE)
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()

    z = open_zip(args)
    meta = pd.read_csv(io.BytesIO(z.read("plantseg/Metadata.csv")), encoding="utf-8-sig")

    if args.list:
        print(meta.groupby(["Plant", "Disease"]).size().to_string())
        return

    sel = meta[meta.Disease.isin(args.diseases)] if args.diseases else meta[meta.Plant.isin(args.plants)]
    if not args.keep_non_leaf:
        sel = sel[~sel.Disease.str.contains("|".join(NON_LEAF))]
    sel = sel[~sel.Disease.isin(args.exclude)]
    if sel.empty:
        sys.exit("Tập con rỗng — kiểm tra lại --plants/--diseases (xem --list).")
    print("Tập con đã chọn:\n", sel.groupby(["Disease", "Split"]).size().unstack(fill_value=0).to_string())

    for d in (C.DATA_PROC, C.DATA_YOLO):
        if d.exists():
            shutil.rmtree(d)
    names = set(z.namelist())
    rows, skipped = [], 0
    remote_url = getattr(z, "remote_url", None)

    def load(r):
        split = SPLIT_MAP[r.Split]
        keys = (f"plantseg/images/{split}/{r.Name}", f"plantseg/annotations/{split}/{r['Label file']}")
        if not all(k in names for k in keys):
            return r, None, None
        if remote_url:
            return r, *(fetch_member(remote_url, z.getinfo(k)) for k in keys)
        return r, *(z.read(k) for k in keys)

    from concurrent.futures import ThreadPoolExecutor
    records = [r for _, r in sel.iterrows()]
    pool = ThreadPoolExecutor(4 if remote_url else 1)

    for r, img_b, msk_b in tqdm(pool.map(load, records), total=len(records), desc="Trích xuất"):
        split = SPLIT_MAP[r.Split]
        if img_b is None:
            skipped += 1
            continue
        img = decode(img_b, cv2.IMREAD_COLOR)
        mask = decode(msk_b, cv2.IMREAD_UNCHANGED)
        if img is None or mask is None:
            skipped += 1
            continue
        if mask.ndim == 3:
            mask = mask.max(axis=2)
        if mask.shape[:2] != img.shape[:2]:
            mask = cv2.resize(mask, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
        img, mask = resize_pair(img, mask, args.max_side)
        binary = (mask > 0).astype(np.uint8)       # mọi lớp bệnh -> 1 lớp "vết bệnh"
        stem = Path(r.Name).stem

        pdir = C.DATA_PROC / split
        (pdir / "images").mkdir(parents=True, exist_ok=True)
        (pdir / "masks").mkdir(parents=True, exist_ok=True)
        cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tofile(str(pdir / "images" / f"{stem}.jpg"))
        cv2.imencode(".png", binary * 255)[1].tofile(str(pdir / "masks" / f"{stem}.png"))

        ydir_i, ydir_l = C.DATA_YOLO / "images" / split, C.DATA_YOLO / "labels" / split
        ydir_i.mkdir(parents=True, exist_ok=True)
        ydir_l.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(pdir / "images" / f"{stem}.jpg", ydir_i / f"{stem}.jpg")
        (ydir_l / f"{stem}.txt").write_text("\n".join(mask_to_yolo(binary)), encoding="utf-8")

        rows.append({"name": stem, "split": split, "plant": r.Plant, "disease": r.Disease,
                     "height": img.shape[0], "width": img.shape[1],
                     "mask_ratio": float(binary.mean()), "license": r.License, "url": r.URL})

    pd.DataFrame(rows).to_csv(C.DATA_PROC / "meta.csv", index=False, encoding="utf-8-sig")
    (C.DATA_YOLO / "data.yaml").write_text(
        f"path: {C.DATA_YOLO.as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\n"
        "names:\n  0: lesion\n", encoding="utf-8")
    shutil.make_archive(str(C.DATA_PROC.parent / "yolo"), "zip", C.DATA_YOLO.parent, "yolo")

    df = pd.DataFrame(rows)
    print(f"\nXong: {len(df)} ảnh (bỏ qua {skipped}).")
    print(df.groupby("split").size().to_string())
    print(f"-> {C.DATA_PROC}\n-> {C.DATA_YOLO}\n-> {C.DATA_PROC.parent / 'yolo.zip'}")


if __name__ == "__main__":
    main()
