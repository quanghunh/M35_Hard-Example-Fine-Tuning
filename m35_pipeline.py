"""
Các bước M35 sau khi đã đào ca khó (Bước 5–8 của kế hoạch).
Dùng trong notebook:  import m35_pipeline as mp
"""
import csv, json, random
from pathlib import Path

CLASSES = ["pedestrian", "rider", "car", "truck", "bus", "train",
           "motorcycle", "bicycle", "traffic light", "traffic sign"]


def _names(path):
    return [l.strip() for l in Path(path).read_text().splitlines() if l.strip()]


def write_yaml(data_dir, train, val, out_path):
    """train/val: thư mục ảnh (tương đối với data_dir) hoặc file .txt danh sách ảnh (đường dẫn tuyệt đối)."""
    data_dir = Path(data_dir).resolve()
    Path(out_path).write_text(
        f"path: {data_dir}\ntrain: {train}\nval: {val}\nnames:\n" +
        "".join(f"  {i}: {n}\n" for i, n in enumerate(CLASSES)))
    return str(out_path)


def make_ft_sets(data_dir, hardness_csv, out_dir, n_hard=700, n_replay=300, seed=42, priority_tags=None):
    """
    Bước 5: tạo 2 tập fine-tune cùng cỡ.
      HARD   = n_hard ảnh khó nhất trong pool + n_replay ảnh replay từ base
      RANDOM = n_hard ảnh ngẫu nhiên trong pool + cùng n_replay ảnh replay đó
    priority_tags: vd ['A5:night', 'A6:small'] -> ưu tiên ảnh có các nhãn này (theo image_tags hoặc
                   top_object_tags_of_misses), xếp theo điểm khó; thiếu thì lấy thêm theo điểm khó chung.
    """
    data_dir, out = Path(data_dir).resolve(), Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(open(hardness_csv, encoding="utf-8")))
    rows.sort(key=lambda r: -float(r["hardness"]))
    if priority_tags:
        pri = [r for r in rows if any(t in (r["image_tags"] + ";" + r["top_object_tags_of_misses"]).split(";")
                                      for t in priority_tags) and float(r["hardness"]) > 0]
        rest = [r for r in rows if r not in pri]
        rows = pri + rest
        print(f"Ảnh thuộc nhóm ưu tiên {priority_tags}: {len(pri)}")
    hard = [r["image"] for r in rows[:n_hard]]
    pool = _names(data_dir / "pool.txt")
    rnd = random.Random(seed).sample(pool, n_hard)
    replay = random.Random(seed + 1).sample(_names(data_dir / "base.txt"), n_replay)

    def paths(names, sub):
        return [str(data_dir / sub / "images" / n) for n in names]

    files = {"ft_hard.txt": paths(hard, "pool") + paths(replay, "base"),
             "ft_random.txt": paths(rnd, "pool") + paths(replay, "base"),
             "replay.txt": paths(replay, "base")}
    for k, v in files.items():
        (out / k).write_text("\n".join(v) + "\n")
    overlap = len(set(hard) & set(rnd))
    info = {"n_hard": len(hard), "n_random": len(rnd), "n_replay": len(replay),
            "overlap_hard_random": overlap, "priority_tags": priority_tags or []}
    (out / "ft_sets_info.json").write_text(json.dumps(info, indent=2))
    print(f"Tập HARD: {len(files['ft_hard.txt'])} ảnh · Tập RANDOM: {len(files['ft_random.txt'])} ảnh · "
          f"trùng giữa 700 khó và 700 ngẫu nhiên: {overlap}")
    for name in ("ft_hard", "ft_random"):
        write_yaml(data_dir, str(out / f"{name}.txt"), "m0val/images", out / f"data_{name}.yaml")
    return info


def make_hard_subset(data_dir, hardness_eval_csv, out_dir, frac=0.3):
    """Bước 6: Hard subset = frac ảnh eval khó nhất theo M0 (chốt 1 lần, dùng cho cả 3 model)."""
    data_dir, out = Path(data_dir).resolve(), Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    rows = sorted(csv.DictReader(open(hardness_eval_csv, encoding="utf-8")), key=lambda r: -float(r["hardness"]))
    k = round(len(rows) * frac)
    hard = [str(data_dir / "eval" / "images" / r["image"]) for r in rows[:k]]
    (out / "hard_subset.txt").write_text("\n".join(hard) + "\n")
    write_yaml(data_dir, "base/images", str(out / "hard_subset.txt"), out / "data_eval_hard.yaml")
    write_yaml(data_dir, "base/images", "eval/images", out / "data_eval_all.yaml")
    print(f"Hard subset: {k}/{len(rows)} ảnh eval")
    return k


def finetune(m0_path, data_yaml, name, project, epochs=10, lr0=0.001, imgsz=640, batch=32, seed=42, **kw):
    """Bước 7: fine-tune từ M0. optimizer đặt cố định để lr0 có hiệu lực (optimizer='auto' bỏ qua lr0)."""
    from ultralytics import YOLO
    m = YOLO(m0_path)
    m.train(data=data_yaml, epochs=epochs, lr0=lr0, lrf=1.0, optimizer="SGD", warmup_epochs=0,
            imgsz=imgsz, batch=batch, seed=seed, deterministic=True,
            project=project, name=name, exist_ok=True, **kw)
    return str(Path(m.trainer.save_dir) / "weights" / "best.pt")


def evaluate(models, yamls, out_dir, imgsz=640, batch=32):
    """
    Bước 8: đánh giá mọi model trên mọi tập.
    models: {'M0': path, 'M_random': path, 'M_hard': path}; yamls: {'Hard subset': yaml, 'Eval set': yaml}
    Ghi results.csv (tổng) và results_per_class.csv (AP50 theo lớp).
    """
    from ultralytics import YOLO
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows, per_cls = [], []
    for mname, mpath in models.items():
        model = YOLO(mpath)
        for sname, y in yamls.items():
            r = model.val(data=y, split="val", imgsz=imgsz, batch=batch, plots=False, verbose=False,
                          project=str(out / "val_runs"), name=f"{mname}_{sname}".replace(" ", "_"), exist_ok=True)
            b = r.box
            rows.append({"model": mname, "subset": sname, "precision": round(float(b.mp), 4),
                         "recall": round(float(b.mr), 4), "mAP50": round(float(b.map50), 4),
                         "mAP50-95": round(float(b.map), 4)})
            for i, c in enumerate(b.ap_class_index):
                per_cls.append({"model": mname, "subset": sname, "class": CLASSES[int(c)],
                                "AP50": round(float(b.ap50[i]), 4), "recall": round(float(b.r[i]), 4)})
    for fn, data in (("results.csv", rows), ("results_per_class.csv", per_cls)):
        with open(out / fn, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0].keys()))
            w.writeheader()
            w.writerows(data)
    return rows
