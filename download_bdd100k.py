"""
Tải BDD100K về máy.

  pip install kagglehub requests
  python download_bdd100k.py --source kaggle                  # mặc định: bản Kaggle solesensei/solesensei_bdd100k
  python download_bdd100k.py --source ninja --dst D:\bdd100k_raw   # bản Dataset Ninja (Dropbox), tải tiếp được nếu đứt mạng

Sau khi tải xong, script in ra thư mục dữ liệu. Dùng thư mục đó cho --src của prepare_data.py.
"""
import argparse, sys, tarfile
from pathlib import Path

NINJA_URL = ("https://www.dropbox.com/scl/fi/2gitvz62wsy6te1zaomqv/bdd100k-images-100k-DatasetNinja.tar"
             "?rlkey=bclcqsxntnauem34o2ln6lwh3&dl=1")


def from_kaggle():
    import kagglehub
    print("Đang tải từ Kaggle (khoảng vài GB, có thanh tiến trình)...")
    path = kagglehub.dataset_download("solesensei/solesensei_bdd100k")
    return Path(path)


def from_ninja(dst):
    import requests
    dst.mkdir(parents=True, exist_ok=True)
    arch = dst / "bdd100k_ninja.tar"
    done = arch.stat().st_size if arch.exists() else 0
    headers = {"User-Agent": "Mozilla/5.0"}
    if done:
        headers["Range"] = f"bytes={done}-"
        print(f"Tải tiếp từ {done / 1e9:.2f} GB")
    with requests.get(NINJA_URL, headers=headers, stream=True, timeout=60) as r:
        if "text/html" in r.headers.get("content-type", ""):
            sys.exit("Dropbox trả về trang web thay vì file (link đang bị khóa hoặc đã gỡ). Thử --source kaggle.")
        if r.status_code == 416:
            print("File đã tải đủ.")
        else:
            r.raise_for_status()
            mode = "ab" if r.status_code == 206 else "wb"
            total = int(r.headers.get("content-length", 0)) + (done if mode == "ab" else 0)
            got = done if mode == "ab" else 0
            with open(arch, mode) as f:
                for chunk in r.iter_content(1 << 20):
                    f.write(chunk)
                    got += len(chunk)
                    print(f"\r  {got / 1e9:.2f} / {total / 1e9:.2f} GB", end="", flush=True)
            print()
    print("Đang giải nén...")
    with tarfile.open(arch) as t:
        try:
            t.extractall(dst, filter="data")   # Python >= 3.12: chặn đường dẫn nguy hiểm trong file nén
        except TypeError:
            t.extractall(dst)
    arch.unlink()
    return dst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["kaggle", "ninja"], default="kaggle")
    ap.add_argument("--dst", default="bdd100k_raw", help="thư mục lưu (chỉ dùng cho --source ninja)")
    a = ap.parse_args()
    path = from_kaggle() if a.source == "kaggle" else from_ninja(Path(a.dst))
    print("\nXong. Dữ liệu ở:", path)
    dirs = sorted({p.parent for p in Path(path).rglob("*.json")})[:10]
    print("Các thư mục có file .json:", *dirs, sep="\n  ")
    print(f'\nBước tiếp theo:\n  python prepare_data.py --src "{path}" --dst m35_data --inspect')


if __name__ == "__main__":
    main()
