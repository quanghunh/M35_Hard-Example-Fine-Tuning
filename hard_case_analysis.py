"""
Phân tích ca khó cho M35: model sai ở đâu, sai kiểu gì, thuộc định nghĩa ca khó nào.

Đầu vào
  --images   thư mục ảnh (vd mining pool)
  --labels   thư mục nhãn YOLO .txt (cls cx cy w h, chuẩn hóa 0-1), cùng tên với ảnh
  --model    file trọng số YOLO (vd M0.pt)  HOẶC  --preds  thư mục dự đoán YOLO .txt (cls cx cy w h conf)
  --meta     (tùy chọn) meta.csv: image,weather,timeofday,scene
  --objects  (tùy chọn) objects.csv: image,idx,occluded,truncated   (idx = số dòng trong file nhãn, từ 0)
  --flip     (tùy chọn, cần --model) chạy thêm ảnh lật ngang để đo bất đồng (A4)

Đầu ra (trong --out)
  errors_objects.csv      mỗi dòng 1 lỗi: kiểu lỗi, lớp, kích thước, các nhãn ca khó
  hardness_per_image.csv  mỗi ảnh: TP/FN/FP, điểm khó = FN + 0.5*FP, kiểu lỗi chính, nhãn ca khó
  summary_by_definition.csv  mỗi định nghĩa ca khó: số vật/ảnh, số lỗi, tỉ lệ lỗi, lỗi vượt mức
  summary_by_class.csv, confusion.csv
  report.md               báo cáo tóm tắt, xếp hạng nhóm nên ưu tiên sửa
"""
import argparse, csv, json, math, random
from collections import Counter, defaultdict
from pathlib import Path

CLASSES = ["pedestrian", "rider", "car", "truck", "bus", "train",
           "motorcycle", "bicycle", "traffic light", "traffic sign"]
IMG_EXT = {".jpg", ".jpeg", ".png"}

ERR_VI = {
    "FN_missed": "Bỏ sót hoàn toàn",
    "FN_wrong_class": "Phát hiện nhưng gán sai lớp",
    "FN_poor_loc": "Phát hiện nhưng hộp lệch (IoU<0.5)",
    "FP_background": "Báo nhầm vật không có thật",
    "FP_duplicate": "Hộp trùng lặp",
    "FP_wrong_class": "Hộp đúng chỗ nhưng sai lớp",
    "FP_poor_loc": "Hộp lệch so với vật thật",
}
TAG_VI = {
    "A5:night": "A5 · Ban đêm", "A5:dawn/dusk": "A5 · Bình minh/hoàng hôn",
    "A5:rainy": "A5 · Mưa", "A5:snowy": "A5 · Tuyết", "A5:foggy": "A5 · Sương mù",
    "A5:overcast": "A5 · Trời u ám", "A5:partly cloudy": "A5 · Có mây",
    "A5:highway": "A5 · Cao tốc", "A5:city street": "A5 · Phố", "A5:residential": "A5 · Khu dân cư",
    "A5:tunnel": "A5 · Hầm", "A5:parking lot": "A5 · Bãi đỗ", "A5:gas stations": "A5 · Trạm xăng",
    "A6:small": "A6 · Vật nhỏ (<32x32 px)", "A6:occluded": "A6 · Bị che khuất",
    "A6:truncated": "A6 · Bị cắt mép", "A6:rare_class": "A6 · Lớp hiếm",
    "A6:crowded": "A6 · Ảnh đông vật (top 10%)",
    "A7:weak_class": "A7 · Lớp yếu (3 lớp recall thấp nhất)",
    "A3:uncertain": "A3 · Nhiều hộp không chắc chắn (conf 0.3-0.6)",
    "A4:flip_disagree": "A4 · Ảnh gốc và ảnh lật cho kết quả lệch",
}


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def yolo_to_xyxy(cx, cy, w, h, W, H):
    return [(cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H]


def read_yolo(path, W, H, with_conf=False):
    out = []
    if not path.exists():
        return out
    for line in path.read_text().split("\n"):
        p = line.split()
        if len(p) < 5:
            continue
        c = int(float(p[0]))
        box = yolo_to_xyxy(*map(float, p[1:5]), W, H)
        conf = float(p[5]) if with_conf and len(p) > 5 else 1.0
        out.append((c, box, conf))
    return out


def image_size(path):
    try:
        from PIL import Image
        with Image.open(path) as im:
            return im.size
    except Exception:
        return 1280, 720  # kích thước chuẩn của BDD100K


def match(gts, preds, thr):
    """Ghép tham lam theo confidence, cùng lớp, IoU >= thr. Trả về dict pred_idx->gt_idx."""
    order = sorted(range(len(preds)), key=lambda i: -preds[i][2])
    used, m = set(), {}
    for pi in order:
        pc, pb, _ = preds[pi]
        best, bj = thr, -1
        for gj, (gc, gb) in enumerate(gts):
            if gj in used or gc != pc:
                continue
            v = iou(pb, gb)
            if v >= best:
                best, bj = v, gj
        if bj >= 0:
            used.add(bj)
            m[pi] = bj
    return m


def classify_errors(gts, preds, m, thr):
    """Phân loại mọi hộp thật bị sót và mọi hộp dự đoán thừa."""
    matched_g = set(m.values())
    errs = []
    for gj, (gc, gb) in enumerate(gts):
        if gj in matched_g:
            continue
        best_other, oc, best_same = 0, None, 0
        for pc, pb, _ in preds:
            v = iou(pb, gb)
            if pc != gc and v > best_other:
                best_other, oc = v, pc
            if pc == gc and v > best_same:
                best_same = v
        if best_other >= thr:
            errs.append(dict(kind="FN_wrong_class", gt=gj, gc=gc, pc=oc, iou=best_other))
        elif best_same >= 0.1:
            errs.append(dict(kind="FN_poor_loc", gt=gj, gc=gc, pc=gc, iou=best_same))
        else:
            errs.append(dict(kind="FN_missed", gt=gj, gc=gc, pc=None, iou=max(best_same, best_other)))
    for pi, (pc, pb, conf) in enumerate(preds):
        if pi in m:
            continue
        same_matched, other, same = 0, (0, None, None), 0
        for gj, (gc, gb) in enumerate(gts):
            v = iou(pb, gb)
            if gc == pc and gj in matched_g and v > same_matched:
                same_matched = v
            if gc != pc and v > other[0]:
                other = (v, gc, gj)
            if gc == pc and v > same:
                same = v
        if same_matched >= thr:
            errs.append(dict(kind="FP_duplicate", pred=pi, pc=pc, gc=pc, conf=conf, iou=same_matched))
        elif other[0] >= thr:
            errs.append(dict(kind="FP_wrong_class", pred=pi, pc=pc, gc=other[1], gt=other[2], conf=conf, iou=other[0]))
        elif same >= 0.1:
            errs.append(dict(kind="FP_poor_loc", pred=pi, pc=pc, gc=pc, conf=conf, iou=same))
        else:
            errs.append(dict(kind="FP_background", pred=pi, pc=pc, gc=None, conf=conf, iou=max(same, other[0])))
    return errs


def load_csv(path, key_cols):
    d = {}
    if path and Path(path).exists():
        for r in csv.DictReader(open(path, encoding="utf-8")):
            d[tuple(r[k] for k in key_cols)] = r
    return d


def truthy(v):
    return str(v).strip().lower() in {"1", "true", "yes"}


def run_model(model_path, img_paths, conf_min, imgsz, flip):
    from ultralytics import YOLO
    import numpy as np
    from PIL import Image
    model = YOLO(model_path)
    preds, flip_preds = {}, {}
    for i in range(0, len(img_paths), 32):
        batch = img_paths[i:i + 32]
        for p, r in zip(batch, model.predict([str(x) for x in batch], conf=conf_min,
                                             imgsz=imgsz, verbose=False)):
            preds[p.stem] = [(int(c), b.tolist(), float(s)) for c, b, s in
                             zip(r.boxes.cls.cpu(), r.boxes.xyxy.cpu(), r.boxes.conf.cpu())]
        if flip:
            arrs = [np.ascontiguousarray(np.asarray(Image.open(p).convert("RGB"))[:, ::-1, ::-1]) for p in batch]
            for p, a, r in zip(batch, arrs, model.predict(arrs, conf=conf_min, imgsz=imgsz, verbose=False)):
                W = a.shape[1]
                flip_preds[p.stem] = [(int(c), [W - b[2], b[1], W - b[0], b[3]], float(s)) for c, b, s in
                                      zip(r.boxes.cls.cpu(), r.boxes.xyxy.cpu().tolist(), r.boxes.conf.cpu())]
        print(f"  dự đoán {min(i + 32, len(img_paths))}/{len(img_paths)} ảnh", flush=True)
    return preds, flip_preds


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--model")
    ap.add_argument("--preds")
    ap.add_argument("--meta")
    ap.add_argument("--objects")
    ap.add_argument("--out", default="hard_case_report")
    ap.add_argument("--conf", type=float, default=0.25, help="ngưỡng confidence để tính TP/FP (mặc định 0.25)")
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--small", type=float, default=32, help="cạnh căn bậc hai diện tích dưới mức này (px) = vật nhỏ")
    ap.add_argument("--rare-frac", type=float, default=0.02, help="lớp chiếm dưới tỉ lệ này số vật = lớp hiếm")
    ap.add_argument("--weak-classes", help="danh sách lớp yếu, cách nhau dấu phẩy; bỏ trống = tự lấy 3 lớp recall thấp nhất")
    ap.add_argument("--uncertain-min", type=int, default=3, help="số hộp conf 0.3-0.6 tối thiểu để gắn A3")
    ap.add_argument("--flip", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="chỉ chạy N ảnh đầu (để thử nhanh)")
    a = ap.parse_args()
    if not a.model and not a.preds:
        ap.error("cần --model hoặc --preds")

    img_paths = sorted(p for p in Path(a.images).iterdir() if p.suffix.lower() in IMG_EXT)
    if a.limit:
        img_paths = img_paths[:a.limit]
    print(f"{len(img_paths)} ảnh")
    meta = {k[0]: v for k, v in load_csv(a.meta, ["image"]).items()}
    objs = load_csv(a.objects, ["image", "idx"])

    flip_preds = {}
    if a.model:
        raw_preds, flip_preds = run_model(a.model, img_paths, 0.1, a.imgsz, a.flip)

    # ---- lượt 1: ghép và phân loại lỗi ----
    images, n_bad_cls = [], 0
    for p in img_paths:
        name = p.name
        W, H = image_size(p)
        gts_full = read_yolo(Path(a.labels) / (p.stem + ".txt"), W, H)
        gts = [(c, b) for c, b, _ in gts_full]
        allp = raw_preds[p.stem] if a.model else read_yolo(Path(a.preds) / (p.stem + ".txt"), W, H, True)
        bad = [x for x in allp if not 0 <= x[0] < len(CLASSES)]
        if bad:
            n_bad_cls += len(bad)
            allp = [x for x in allp if 0 <= x[0] < len(CLASSES)]
        preds = [x for x in allp if x[2] >= a.conf]
        n_unc = sum(1 for x in allp if 0.3 <= x[2] <= 0.6)
        m = match(gts, preds, a.iou)
        errs = classify_errors(gts, preds, m, a.iou)
        flip_dis = None
        if a.flip and p.stem in flip_preds:
            fp = [x for x in flip_preds[p.stem] if x[2] >= a.conf]
            mm = match([(c, b) for c, b, _ in preds], fp, a.iou)
            denom = max(len(preds), len(fp), 1)
            flip_dis = 1 - len(mm) / denom
        images.append(dict(name=name, W=W, H=H, gts=gts, preds=preds, m=m, errs=errs,
                           n_unc=n_unc, flip_dis=flip_dis))

    if n_bad_cls:
        print(f"CẢNH BÁO: bỏ qua {n_bad_cls} hộp có mã lớp ngoài 0-9. Model phải được train trên đúng 10 lớp BDD (thứ tự như CLASSES).")

    # ---- thống kê để định nghĩa lớp hiếm, lớp yếu, ảnh đông vật ----
    gt_count, tp_count = Counter(), Counter()
    for im in images:
        for c, _ in im["gts"]:
            gt_count[c] += 1
        for gj in im["m"].values():
            tp_count[im["gts"][gj][0]] += 1
    total_gt = sum(gt_count.values()) or 1
    rare = {c for c in range(len(CLASSES)) if 0 < gt_count[c] / total_gt < a.rare_frac}
    recall = {c: tp_count[c] / gt_count[c] for c in gt_count if gt_count[c] > 0}
    if a.weak_classes:
        weak = {CLASSES.index(x.strip()) for x in a.weak_classes.split(",")}
    else:
        weak = set(sorted((c for c in recall if gt_count[c] >= 20), key=lambda c: recall[c])[:3])
    ngt_sorted = sorted(len(im["gts"]) for im in images)
    crowd_thr = ngt_sorted[int(0.9 * (len(ngt_sorted) - 1))] if ngt_sorted else 0
    crowd_thr = max(crowd_thr, 1)

    def obj_tags(name, gj, c, box):
        t = []
        if math.sqrt(max(0, (box[2] - box[0]) * (box[3] - box[1]))) < a.small:
            t.append("A6:small")
        o = objs.get((name, str(gj))) or objs.get((Path(name).stem, str(gj)))
        if o:
            if truthy(o.get("occluded")):
                t.append("A6:occluded")
            if truthy(o.get("truncated")):
                t.append("A6:truncated")
        if c in rare:
            t.append("A6:rare_class")
        if c in weak:
            t.append("A7:weak_class")
        return t

    def img_tags(im):
        t = []
        md = meta.get(im["name"]) or meta.get(Path(im["name"]).stem) or {}
        tod, wea, sce = md.get("timeofday", ""), md.get("weather", ""), md.get("scene", "")
        if tod in ("night", "dawn/dusk"):
            t.append(f"A5:{tod}")
        if wea and wea not in ("clear", "undefined"):
            t.append(f"A5:{wea}")
        if sce and sce != "undefined":
            t.append(f"A5:{sce}")
        if len(im["gts"]) >= crowd_thr and len(im["gts"]) > 0:
            t.append("A6:crowded")
        if im["n_unc"] >= a.uncertain_min:
            t.append("A3:uncertain")
        if im["flip_dis"] is not None and im["flip_dis"] >= 0.3:
            t.append("A4:flip_disagree")
        return t, md

    # ---- lượt 2: ghi file ----
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    obj_stat = defaultdict(lambda: Counter())   # tag -> n, fn
    img_stat = defaultdict(lambda: Counter())   # tag -> images, gt, fn, fp
    err_type = Counter()
    err_type_by_tag = defaultdict(Counter)
    confusion = Counter()
    fn_cls, fp_cls = Counter(), Counter()
    tot = Counter()
    rows_img = []
    with open(out / "errors_objects.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["image", "error_type", "error_vi", "gt_class", "pred_class", "conf", "iou",
                    "box_px", "object_tags", "image_tags", "x1", "y1", "x2", "y2"])
        for im in images:
            itags, md = img_tags(im)
            fn_ids = {e["gt"] for e in im["errs"] if e["kind"].startswith("FN")}
            # thống kê theo vật
            for gj, (c, b) in enumerate(im["gts"]):
                for t in obj_tags(im["name"], gj, c, b) + itags + ["ALL"]:
                    obj_stat[t]["n"] += 1
                    obj_stat[t]["fn"] += gj in fn_ids
            for pi, gj in im["m"].items():
                confusion[(CLASSES[im["gts"][gj][0]], CLASSES[im["preds"][pi][0]])] += 1
            kinds = Counter()
            for e in im["errs"]:
                k = e["kind"]
                kinds[k] += 1
                err_type[k] += 1
                if k.startswith("FN"):
                    c, b = im["gts"][e["gt"]]
                    ot = obj_tags(im["name"], e["gt"], c, b)
                    fn_cls[c] += 1
                    confusion[(CLASSES[c], CLASSES[e["pc"]] if e["pc"] is not None else "(không phát hiện)")] += 1
                else:
                    c, b, _ = im["preds"][e["pred"]]
                    ot = []
                    fp_cls[c] += 1
                    if k == "FP_background":
                        confusion[("(nền)", CLASSES[c])] += 1
                for t in ot + itags:
                    err_type_by_tag[t][k] += 1
                w.writerow([im["name"], k, ERR_VI[k],
                            CLASSES[e["gc"]] if e.get("gc") is not None else "",
                            CLASSES[e["pc"]] if e.get("pc") is not None else "",
                            f"{e['conf']:.3f}" if "conf" in e else "", f"{e['iou']:.2f}",
                            int(math.sqrt(max(0, (b[2] - b[0]) * (b[3] - b[1])))),
                            ";".join(ot), ";".join(itags), *[int(v) for v in b]])
            tp, fn = len(im["m"]), sum(v for k, v in kinds.items() if k.startswith("FN"))
            fp = sum(v for k, v in kinds.items() if k.startswith("FP"))
            for t in itags + ["ALL"]:
                img_stat[t]["images"] += 1
                img_stat[t]["gt"] += len(im["gts"])
                img_stat[t]["fn"] += fn
                img_stat[t]["fp"] += fp
            tot["fn"] += fn
            tot["fp"] += fp
            # nguyên nhân chính của ảnh: kiểu lỗi nhiều nhất + nhãn vật xuất hiện nhiều nhất trong các vật bị sót
            ot_counter = Counter(t for e in im["errs"] if e["kind"].startswith("FN")
                                 for t in obj_tags(im["name"], e["gt"], *im["gts"][e["gt"]]))
            rows_img.append([im["name"], len(im["gts"]), tp, fn, fp, round(fn + 0.5 * fp, 2),
                             round(fn / max(1, len(im["gts"])), 3),
                             kinds.most_common(1)[0][0] if kinds else "",
                             ";".join(f"{k}={v}" for k, v in kinds.most_common()),
                             ";".join(t for t, _ in ot_counter.most_common(3)),
                             ";".join(itags), im["n_unc"],
                             "" if im["flip_dis"] is None else round(im["flip_dis"], 3),
                             md.get("weather", ""), md.get("timeofday", ""), md.get("scene", "")])

    rows_img.sort(key=lambda r: -r[5])
    with open(out / "hardness_per_image.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["image", "n_gt", "TP", "FN", "FP", "hardness", "fn_rate", "main_error",
                    "error_breakdown", "top_object_tags_of_misses", "image_tags", "n_uncertain",
                    "flip_disagree", "weather", "timeofday", "scene"])
        w.writerows(rows_img)

    # ---- tổng hợp theo định nghĩa ----
    base_miss = obj_stat["ALL"]["fn"] / max(1, obj_stat["ALL"]["n"])
    base_err_per_img = (img_stat["ALL"]["fn"] + img_stat["ALL"]["fp"]) / max(1, img_stat["ALL"]["images"])
    summary = []
    for t in sorted(set(obj_stat) | set(img_stat)):
        if t == "ALL":
            continue
        n, fnv = obj_stat[t]["n"], obj_stat[t]["fn"]
        miss = fnv / n if n else 0
        excess = fnv - n * base_miss
        ist = img_stat.get(t)
        top_err = err_type_by_tag[t].most_common(1)
        summary.append(dict(
            definition=t, name_vi=TAG_VI.get(t, t), level="ảnh" if ist else "vật",
            n_images=ist["images"] if ist else "", n_objects=n, missed=fnv,
            miss_rate=round(miss, 3), lift=round(miss / base_miss, 2) if base_miss else "",
            share_of_all_misses=round(fnv / max(1, tot["fn"]), 3),
            excess_misses=round(excess, 1),
            fp_in_images=ist["fp"] if ist else "",
            errors_per_image=round((ist["fn"] + ist["fp"]) / ist["images"], 2) if ist else "",
            main_error_type=top_err[0][0] if top_err else ""))
    summary.sort(key=lambda r: -r["excess_misses"])
    with open(out / "summary_by_definition.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()) if summary else ["definition"])
        w.writeheader()
        w.writerows(summary)

    with open(out / "summary_by_class.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["class", "n_gt", "TP", "FN", "FP", "recall", "is_rare", "is_weak"])
        for c, nm in enumerate(CLASSES):
            w.writerow([nm, gt_count[c], tp_count[c], fn_cls[c], fp_cls[c],
                        round(recall.get(c, 0), 3), c in rare, c in weak])
    with open(out / "confusion.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["gt", "pred", "count"])
        for (g, p_), v in confusion.most_common():
            w.writerow([g, p_, v])

    # ---- báo cáo ----
    L = ["# Báo cáo phân tích ca khó", "",
         f"- Số ảnh: {len(images)} · số vật thật: {obj_stat['ALL']['n']} · bỏ sót (FN): {tot['fn']} · báo nhầm (FP): {tot['fp']}",
         f"- Tỉ lệ bỏ sót chung: {base_miss:.1%} · lỗi trung bình mỗi ảnh: {base_err_per_img:.2f}",
         f"- Ngưỡng: conf ≥ {a.conf}, IoU ≥ {a.iou}, vật nhỏ < {a.small:.0f}px, ảnh đông ≥ {crowd_thr} vật",
         f"- Lớp hiếm: {', '.join(CLASSES[c] for c in sorted(rare)) or '(không có)'} · Lớp yếu: {', '.join(CLASSES[c] for c in sorted(weak)) or '(không có)'}",
         "", "## 1. Nên ưu tiên sửa nhóm nào",
         "", "Xếp theo **lỗi vượt mức** = số vật bị sót trong nhóm trừ đi số vật lẽ ra bị sót nếu nhóm này chỉ khó như trung bình. "
         "Con số này cho biết nếu model làm nhóm này tốt bằng mức chung thì bớt được bao nhiêu lỗi. "
         "**Hệ số** = tỉ lệ sót của nhóm / tỉ lệ sót chung (>1 là khó hơn trung bình).", "",
         "| # | Định nghĩa | Số vật | Bị sót | Tỉ lệ sót | Hệ số | % tổng lỗi sót | Lỗi vượt mức | Kiểu lỗi chính |",
         "|---|---|---|---|---|---|---|---|---|"]
    for i, r in enumerate(summary, 1):
        L.append(f"| {i} | {r['name_vi']} | {r['n_objects']} | {r['missed']} | {r['miss_rate']:.1%} | {r['lift']} | "
                 f"{r['share_of_all_misses']:.1%} | {r['excess_misses']} | {ERR_VI.get(r['main_error_type'], '')} |")
    L += ["", "Một vật có thể thuộc nhiều nhóm cùng lúc (vd vừa nhỏ vừa ban đêm), nên tổng % có thể vượt 100%.",
          "", "## 2. Model sai theo kiểu nào", "", "| Kiểu lỗi | Số lượng | % |", "|---|---|---|"]
    tot_err = sum(err_type.values()) or 1
    for k, v in err_type.most_common():
        L.append(f"| {ERR_VI[k]} (`{k}`) | {v} | {v / tot_err:.1%} |")
    L += ["", "## 3. Theo lớp", "", "| Lớp | Số vật | Recall | Bỏ sót | Báo nhầm |", "|---|---|---|---|---|"]
    for c in sorted(gt_count, key=lambda c: recall.get(c, 0)):
        L.append(f"| {CLASSES[c]} | {gt_count[c]} | {recall.get(c, 0):.1%} | {fn_cls[c]} | {fp_cls[c]} |")
    L += ["", "## 4. Nhầm lẫn giữa các lớp (top 10)", "", "| Thật | Model đoán | Số lần |", "|---|---|---|"]
    n = 0
    for (g, p_), v in confusion.most_common():
        if g != p_ and g != "(nền)" and p_ != "(không phát hiện)":
            L.append(f"| {g} | {p_} | {v} |")
            n += 1
            if n == 10:
                break
    L += ["", "## 5. Ảnh khó nhất (top 15 theo điểm khó = FN + 0.5×FP)", "",
          "| Ảnh | Vật | FN | FP | Điểm | Kiểu lỗi chính | Nhãn vật bị sót | Nhãn ảnh |", "|---|---|---|---|---|---|---|---|"]
    for r in rows_img[:15]:
        L.append(f"| {r[0]} | {r[1]} | {r[3]} | {r[4]} | {r[5]} | {ERR_VI.get(r[7], '')} | {r[9]} | {r[10]} |")
    L += ["", "Chi tiết từng lỗi: `errors_objects.csv`. Điểm khó từng ảnh: `hardness_per_image.csv`."]
    (out / "report.md").write_text("\n".join(L), encoding="utf-8")
    print(f"Xong. Xem {out / 'report.md'}")


if __name__ == "__main__":
    main()
