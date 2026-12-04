# Tiền xử lý, hậu xử lý và Multi-Otsu (sinh bởi scripts/check_pre_post_processing.py)

Đo lúc 2026-12-04T12:02:16+07:00; cạnh dài 800, chuyển xám BT.601.

## noisy_circle — Otsu tự động, đối tượng gợi ý theo viền/trung tâm

| Tiền xử lý | Hậu xử lý | t* | IoU | Dice | FP | FN |
|---|---|---:|---:|---:|---:|---:|
| không | không | 126 | 0.8397 | 0.9129 | 1748 | 375 |
| không | open 3×3 | 126 | 0.9519 | 0.9754 | 6 | 547 |
| không | open 5×5 | 126 | 0.8808 | 0.9366 | 3 | 1368 |
| không | close 3×3 | 126 | 0.8336 | 0.9092 | 2291 | 4 |
| không | close 5×5 | 126 | 0.6962 | 0.8209 | 5013 | 3 |
| không | open_close 3×3 | 126 | 0.9901 | 0.9950 | 6 | 108 |
| không | open_close 5×5 | 126 | 0.9517 | 0.9753 | 3 | 552 |
| trung vị 3×3 | không | 120 | 0.9976 | 0.9988 | 14 | 14 |
| trung vị 5×5 | không | 128 | 0.9957 | 0.9979 | 21 | 28 |

## gray_levels_objects — Otsu 2 lớp, Multi-Otsu 3 lớp, K-means

| Phương pháp | Ngưỡng / K | Lớp đối tượng | IoU | Dice |
|---|---|---|---:|---:|
| Otsu 2 lớp | t*=119 | sáng | 0.6667 | 0.8000 |
| Multi-Otsu 3 lớp | (t1, t2)=(62, 182), η=0.9471 | [1, 2] | 1.0000 | 1.0000 |
| K-means xám | K=2 | [1] | 0.6667 | 0.8000 |
| K-means xám | K=3 | [1, 2] | 1.0000 | 1.0000 |
| K-means xám | K=4 | [1, 2, 3] | 1.0000 | 1.0000 |
