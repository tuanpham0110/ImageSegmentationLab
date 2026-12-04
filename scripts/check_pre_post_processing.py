"""Đo IoU của tiền xử lý (lọc trung vị), hậu xử lý hình thái học và Multi-Otsu trên ảnh mẫu có GT.

Chạy: python scripts/check_pre_post_processing.py > docs/results/pre_post_processing.md
(tiêu đề Markdown của tệp kết quả được thêm thủ công ở dòng đầu).
"""

import datetime
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.processing.pipeline import (KMeansParams, MaskPostprocess, default_foreground, default_multi_otsu_foreground,
                                     fit_ground_truth, kmeans_outputs, multi_otsu_outputs, prepare_input, run_kmeans,
                                     run_multi_otsu, run_otsu)
from src.utils.image_io import load_mask_path, load_path
from src.utils.metrics import compare_masks


def ctx(sid, med=1):
    loaded = load_path(ROOT / f"data/sample_images/{sid}.png")
    p = prepare_input(loaded, 800, "luminance", med)
    return p, fit_ground_truth(load_mask_path(ROOT / f"data/ground_truth/{sid}_gt.png"), p)


out = [f"Đo lúc {datetime.datetime.now().astimezone().isoformat(timespec='seconds')}; cạnh dài 800, chuyển xám BT.601.", ""]
out += ["## noisy_circle — Otsu tự động, đối tượng gợi ý theo viền/trung tâm", "",
        "| Tiền xử lý | Hậu xử lý | t* | IoU | Dice | FP | FN |", "|---|---|---:|---:|---:|---:|---:|"]
for med in (1, 3, 5):
    p, gt = ctx("noisy_circle", med)
    ops = [("none", 3), ("open", 3), ("open", 5), ("close", 3), ("close", 5), ("open_close", 3), ("open_close", 5)] if med == 1 else [("none", 3)]
    for op, size in ops:
        o = run_otsu(p, "auto", None, MaskPostprocess(op, size))
        s = compare_masks(o.mask, gt)
        pre = "không" if med == 1 else f"trung vị {med}×{med}"
        post = "không" if op == "none" else f"{op} {size}×{size}"
        out.append(f"| {pre} | {post} | {o.threshold_used} | {s.iou:.4f} | {s.dice:.4f} | {s.fp} | {s.fn} |")
out += ["", "## gray_levels_objects — Otsu 2 lớp, Multi-Otsu 3 lớp, K-means", "",
        "| Phương pháp | Ngưỡng / K | Lớp đối tượng | IoU | Dice |", "|---|---|---|---:|---:|"]
p, gt = ctx("gray_levels_objects")
o = run_otsu(p, "auto")
s = compare_masks(o.mask, gt)
out.append(f"| Otsu 2 lớp | t*={o.threshold_used} | {'tối' if o.invert else 'sáng'} | {s.iou:.4f} | {s.dice:.4f} |")
r, lab = run_multi_otsu(p)
m = multi_otsu_outputs(p, r, lab, default_multi_otsu_foreground(lab))
s = compare_masks(m.mask, gt)
out.append(f"| Multi-Otsu 3 lớp | (t1, t2)={r.thresholds}, η={r.separability:.4f} | {m.foreground_classes} | {s.iou:.4f} | {s.dice:.4f} |")
for k in (2, 3, 4):
    res = run_kmeans(p, KMeansParams(k=k, feature="gray"))
    ko = kmeans_outputs(p, res, default_foreground(res))
    s = compare_masks(ko.mask, gt)
    out.append(f"| K-means xám | K={k} | {ko.foreground_clusters} | {s.iou:.4f} | {s.dice:.4f} |")
print("\n".join(out))
