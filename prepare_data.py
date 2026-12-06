"""
Chuyển BDD100K sang YOLO. Nhận cả 2 dạng: bản Dataset Ninja (Supervisely JSON) và bản gốc BDD
(1 file JSON mỗi split, vd Kaggle / ETH: bdd100k_labels_images_train.json hoặc det_train.json) và chia tập cho M35.

  python prepare_data.py --src <thư mục đã tải từ Ninja> --dst /content/m35_data --inspect   # chỉ xem cấu trúc
  python prepare_data.py --src <...> --dst /content/m35_data                                    # chuyển + chia tập

Chia tập (seed cố định, không trùng nhau):
  base  = 3000 ảnh train   -> train M0
  m0val =  500 ảnh train   -> chọn checkpoint khi train M0 (không đụng tới eval)
  pool  = 7000 ảnh train   -> đào ca khó
  eval  = 2000 ảnh val     -> chỉ để đánh giá cuối
Đầu ra trong --dst:
  <tập>/images/*.jpg, <tập>/labels/*.txt, data_m0.yaml, classes.txt,
  meta.csv (image,split,set,weather,timeofday,scene), objects.csv (image,idx,class,occluded,truncated),
  base.txt, m0val.txt, pool.txt, eval.txt, class_map.csv
"""
import argparse, csv, json, random, shutil, sys
from collections import Counter
from pathlib import Path

CLASSES = ["pedestrian", "rider", "car", "truck", "bus", "train",
           "motorcycle", "bicycle", "traffic light", "traffic sign"]
# tên lớp bên Ninja/Supervisely -> tên lớp BDD gốc
ALIAS = {"person": "pedestrian", "pedestrian": "pedestrian", "rider": "rider", "car": "car",
         "truck": "truck", "bus": "bus", "train": "train", "motor": "motorcycle",
         "motorcycle": "motorcycle", "bike": "bicycle", "bicycle": "bicycle",
         "traffic light": "traffic light", "traffic sign": "traffic sign"}
IMG_EXT = {".jpg", ".jpeg", ".png"}


def find_splits(src):
    """Tìm các cặp (split, thư mục ann, thư mục img). Ninja: <split>/ann/*.json và <split>/img/*.jpg"""
    out = []
    for ann in sorted(src.rglob("ann")):
        if ann.is_dir() and (ann.parent / "img").is_dir():
            out.append((ann.parent.name.lower(), ann, ann.parent / "img"))
    return out


def tag_value(tags, name):
    for t in tags or []:
        if str(t.get("name", "")).lower() == name:
            return t.get("value")
    return None


def tag_flag(tags, key):
    for t in tags or []:
        if key in str(t.get("name", "")).lower():
            v = t.get("value")
            if v is None:
                return True  # tag không có giá trị = có thuộc tính
            return str(v).strip().lower() in {"true", "1", "yes"}
    return False


def parse_ann(path):
    d = json.loads(path.read_text(encoding="utf-8"))
    W, H = d["size"]["width"], d["size"]["height"]
    tags = d.get("tags", [])
    meta = {k: (tag_value(tags, k) or "") for k in ("weather", "timeofday", "scene")}
    boxes, skipped = [], Counter()
    for o in d.get("objects", []):
        name = str(o.get("classTitle", "")).lower()
        if o.get("geometryType") != "rectangle":
            skipped[name] += 1
            continue
        cname = ALIAS.get(name)
        if cname is None:
            skipped[name] += 1
            continue
        (x1, y1), (x2, y2) = o["points"]["exterior"][:2]
        x1, x2 = sorted((max(0, min(W, x1)), max(0, min(W, x2))))
        y1, y2 = sorted((max(0, min(H, y1)), max(0, min(H, y2))))
        if x2 - x1 < 1 or y2 - y1 < 1:
            continue
        boxes.append((CLASSES.index(cname), x1, y1, x2, y2,
                      tag_flag(o.get("tags"), "occlu"), tag_flag(o.get("tags"), "truncat")))
    return W, H, meta, boxes, skipped


def find_bdd_json(src):
    """Bản gốc BDD (Kaggle/ETH): 1 file JSON cho mỗi split + thư mục images/100k/<split>."""
    out = {}
    jsons = sorted(src.rglob("*.json"), key=lambda p: (len(str(p)), str(p)))
    for split in ("train", "val"):
        cands = [p for p in jsons if split in p.name.lower() and
                 ("det" in p.name.lower() or "labels_images" in p.name.lower())
                 and "coco" not in p.name.lower()]
        dirs = [d for d in src.rglob(split) if d.is_dir() and d.parent.name.lower() == "100k"
                and any(d.glob("*.jpg"))]
        if cands and dirs:
            out[split] = (cands[0], dirs[0])
    return out


def bdd_frames(json_path):
    """Đọc file nhãn BDD gốc -> {tên ảnh: (W, H, meta, boxes)}. Ảnh BDD luôn 1280x720."""
    print(f"  đọc {json_path} ...", flush=True)
    data = json.loads(Path(json_path).read_text(encoding="utf-8"))
    res, skipped = {}, Counter()
    for fr in data:
        at = fr.get("attributes") or {}
        meta = {k: at.get(k, "") or "" for k in ("weather", "timeofday", "scene")}
        boxes = []
        for o in fr.get("labels") or []:
            name = str(o.get("category", "")).lower()
            b = o.get("box2d")
            cname = ALIAS.get(name)
            if not b or cname is None:
                skipped[name] += 1
                continue
            x1, x2 = sorted((max(0, min(1280, b["x1"])), max(0, min(1280, b["x2"]))))
            y1, y2 = sorted((max(0, min(720, b["y1"])), max(0, min(720, b["y2"]))))
            if x2 - x1 < 1 or y2 - y1 < 1:
                continue
            oa = o.get("attributes") or {}
            boxes.append((CLASSES.index(cname), x1, y1, x2, y2,
                          bool(oa.get("occluded")), bool(oa.get("truncated"))))
        res[fr["name"]] = (1280, 720, meta, boxes, Counter())
    print(f"  bỏ qua (không phải hộp 10 lớp): {dict(skipped.most_common(8))}")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-base", type=int, default=3000)
    ap.add_argument("--n-m0val", type=int, default=500)
    ap.add_argument("--n-pool", type=int, default=7000)
    ap.add_argument("--n-eval", type=int, default=2000)
    ap.add_argument("--inspect", action="store_true")
    a = ap.parse_args()
    src, dst = Path(a.src).expanduser(), Path(a.dst)

    splits = find_splits(src)
    bdd = {} if splits else find_bdd_json(src)
    if not splits and not bdd:
        sys.exit(f"Không tìm thấy dữ liệu trong {src}: không có cặp ann/+img/ (bản Ninja) "
                 f"và không có file nhãn JSON + images/100k/<split> (bản gốc BDD).")
    if splits:
        print("Định dạng: Supervisely (Dataset Ninja)")
        for s_, ann, img in splits:
            print(f"[{s_}] {sum(1 for _ in ann.glob('*.json'))} file nhãn · {ann}")
    else:
        print("Định dạng: BDD gốc (JSON)")
        for s_, (js, img) in bdd.items():
            print(f"[{s_}] nhãn {js} ({js.stat().st_size / 1e6:.0f} MB) · ảnh {img} ({sum(1 for _ in img.glob('*.jpg'))} file)")

    if a.inspect:
        if bdd:
            js = bdd.get("train", next(iter(bdd.values())))[0]
            frames = bdd_frames(js)
            cls = Counter()
            for _, _, meta, boxes, _ in frames.values():
                for b in boxes:
                    cls[CLASSES[b[0]]] += 1
            print(f"{len(frames)} ảnh có nhãn · hộp theo lớp: {dict(cls.most_common())}")
            k = next(iter(frames))
            print("Mẫu:", k, frames[k][2], frames[k][3][:3])
            return
        s_, ann, img = next(((s_, an, im) for s_, an, im in splits if s_ == "train"), splits[0])
        cls, tagn, geo = Counter(), Counter(), Counter()
        files = sorted(ann.glob("*.json"))[:300]
        for f in files:
            d = json.loads(f.read_text(encoding="utf-8"))
            for t in d.get("tags", []):
                tagn[f"{t.get('name')}={t.get('value')}"] += 1
            for o in d.get("objects", []):
                cls[o.get("classTitle")] += 1
                geo[o.get("geometryType")] += 1
                for t in o.get("tags", []):
                    tagn[f"[vật] {t.get('name')}={t.get('value')}"] += 1
        print("\nLớp (300 file đầu):", dict(cls.most_common()))
        print("Kiểu hình:", dict(geo))
        print("Tag:", dict(tagn.most_common(40)))
        print("\nMột file mẫu:", files[0])
        print(files[0].read_text(encoding="utf-8")[:1500])
        return

    if splits:
        by_split = {s_: (ann, img) for s_, ann, img in splits}
        if "train" not in by_split or "val" not in by_split:
            sys.exit(f"Cần có split train và val, đang có: {list(by_split)}")

        def labeled(split):
            ann, img = by_split[split]
            return [f.name[:-5] for f in sorted(ann.glob("*.json")) if (img / f.name[:-5]).exists()]

        def get(split, name):
            ann, img = by_split[split]
            W, H, meta, boxes, skipped = parse_ann(ann / (name + ".json"))
            return img / name, W, H, meta, boxes, skipped
    else:
        if "train" not in bdd or "val" not in bdd:
            sys.exit(f"Cần có nhãn + ảnh cho train và val, đang có: {list(bdd)}")
        cache = {sp: bdd_frames(bdd[sp][0]) for sp in ("train", "val")}

        def labeled(split):
            img = bdd[split][1]
            return sorted(n for n in cache[split] if (img / n).exists())

        def get(split, name):
            W, H, meta, boxes, skipped = cache[split][name]
            return bdd[split][1] / name, W, H, meta, boxes, skipped

    rng = random.Random(a.seed)
    tr, va = labeled("train"), labeled("val")
    rng.shuffle(tr)
    rng.shuffle(va)
    need = a.n_base + a.n_m0val + a.n_pool
    if len(tr) < need or len(va) < a.n_eval:
        sys.exit(f"Không đủ ảnh: train {len(tr)}/{need}, val {len(va)}/{a.n_eval}")
    sets = {"base": ("train", tr[:a.n_base]),
            "m0val": ("train", tr[a.n_base:a.n_base + a.n_m0val]),
            "pool": ("train", tr[a.n_base + a.n_m0val:need]),
            "eval": ("val", va[:a.n_eval])}
    all_names = [n for _, (_, ns) in sets.items() for n in ns]
    assert len(all_names) == len(set(all_names)), "Có ảnh trùng giữa các tập!"

    dst.mkdir(parents=True, exist_ok=True)
    (dst / "classes.txt").write_text("\n".join(CLASSES) + "\n")
    with open(dst / "class_map.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["ninja_name", "bdd_name", "yolo_id"])
        for k, v in ALIAS.items():
            w.writerow([k, v, CLASSES.index(v)])
    mf = open(dst / "meta.csv", "w", newline="", encoding="utf-8")
    of = open(dst / "objects.csv", "w", newline="", encoding="utf-8")
    mw, ow = csv.writer(mf), csv.writer(of)
    mw.writerow(["image", "split", "set", "weather", "timeofday", "scene", "n_boxes"])
    ow.writerow(["image", "idx", "class", "occluded", "truncated", "w_px", "h_px"])
    cls_count, skipped_all = Counter(), Counter()
    for set_name, (split, names) in sets.items():
        di, dl = dst / set_name / "images", dst / set_name / "labels"
        di.mkdir(parents=True, exist_ok=True)
        dl.mkdir(parents=True, exist_ok=True)
        (dst / f"{set_name}.txt").write_text("\n".join(names) + "\n")
        for i, name in enumerate(names):
            src_img, W, H, meta, boxes, skipped = get(split, name)
            skipped_all.update(skipped)
            shutil.copy2(src_img, di / name)
            lines = []
            for idx, (c, x1, y1, x2, y2, occ, trunc) in enumerate(boxes):
                lines.append(f"{c} {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}")
                ow.writerow([name, idx, CLASSES[c], int(occ), int(trunc), round(x2 - x1), round(y2 - y1)])
                cls_count[CLASSES[c]] += 1
            (dl / (Path(name).stem + ".txt")).write_text("\n".join(lines) + ("\n" if lines else ""))
            mw.writerow([name, split, set_name, meta["weather"], meta["timeofday"], meta["scene"], len(boxes)])
            if (i + 1) % 1000 == 0:
                print(f"  {set_name}: {i + 1}/{len(names)}", flush=True)
        print(f"{set_name}: {len(names)} ảnh")
    mf.close()
    of.close()
    (dst / "data_m0.yaml").write_text(
        f"path: {dst.resolve()}\ntrain: base/images\nval: m0val/images\nnames:\n" +
        "".join(f"  {i}: {n}\n" for i, n in enumerate(CLASSES)))
    print("\nSố hộp theo lớp:", dict(cls_count.most_common()))
    print("Bỏ qua (không phải hộp detection):", dict(skipped_all.most_common()))
    print(f"Xong. Dữ liệu ở {dst}")


if __name__ == "__main__":
    main()
