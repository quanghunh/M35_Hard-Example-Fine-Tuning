# M35 · Hướng dẫn chạy (Hard-example fine-tuning trên BDD100K)

## 1. Trong gói có gì
| File | Dùng để |
|---|---|
| `M35_full_pipeline.ipynb` | Notebook Colab chạy toàn bộ: dữ liệu → M0 → đào ca khó → fine-tune → đánh giá |
| `prepare_data.py` | Chuyển nhãn BDD100K sang YOLO, chia 4 tập (base / m0val / pool / eval), xuất `meta.csv`, `objects.csv` |
| `hard_case_analysis.py` | Chạy model, phân loại từng lỗi và gắn nhãn nhóm ca khó, xuất báo cáo xếp hạng |
| `m35_pipeline.py` | Các bước sau: tạo tập HARD/RANDOM, Hard subset, fine-tune, đánh giá |
| `download_bdd100k.py` | (Chỉ khi chưa có dữ liệu) tải BDD100K từ Kaggle hoặc Dataset Ninja |
| `HUONG_DAN_PHAN_TICH_CA_KHO.md` | Giải thích các kiểu lỗi, định nghĩa ca khó và các file báo cáo |

`prepare_data.py` đọc được cả 2 dạng dữ liệu: **bản gốc BDD** (file nhãn JSON như `det_train.json` hoặc `bdd100k_labels_images_train.json` + thư mục `images/100k/train`, `val`) và **bản Dataset Ninja** (thư mục `train/ann`, `train/img`…).

## 2. Chuẩn bị Google Drive
1. Trên Drive tạo thư mục `m35`, bên trong tạo `scripts`.
2. Upload 3 file vào `MyDrive/m35/scripts/`: `prepare_data.py`, `hard_case_analysis.py`, `m35_pipeline.py`.
3. Chuẩn bị dữ liệu theo **một** trong hai cách ở mục 3.

> ⚠️ Tạo thư mục `m35` **trước** khi chạy notebook. Nếu có 2 thư mục cùng tên `m35` trên Drive, Colab sẽ thấy một cái là `m35 (1)` và báo không tìm thấy file: xóa thư mục thừa đi.

## 3. Đưa dữ liệu lên (chọn 1 cách)

### Cách A (khuyên dùng): chuyển nhãn trên máy, chỉ upload ~1 GB
Trên máy đã có BDD100K (cần Python 3.8+, không cần cài thêm gì):
```
python prepare_data.py --src <thư mục BDD100K> --dst m35_data --inspect
python prepare_data.py --src <thư mục BDD100K> --dst m35_data --seed 42
```
- Lệnh `--inspect` in ra định dạng nhận được, số ảnh và số hộp theo lớp. Kiểm tra có đủ ~70.000 ảnh train, ~10.000 val, đủ 10 lớp rồi mới chạy lệnh thứ hai.
- Nén thư mục `m35_data` thành `m35_data.zip` (thư mục `m35_data` nằm ngay trong file zip), upload vào `MyDrive/m35/`.
- Trong notebook để `RAW = None`.

### Cách B: upload nguyên BDD100K lên Drive
- Nén thư mục BDD100K thành 1 file `.zip` hoặc `.tar` (upload 1 file nhanh hơn nhiều so với 100.000 file lẻ), upload lên Drive.
- Trong notebook, Bước 0, đặt `RAW = '/content/drive/MyDrive/<tên file>.zip'`.
- Notebook sẽ tự giải nén, chuyển nhãn và lưu `m35_data.zip` lên Drive cho các lần sau.

## 4. Chạy notebook
1. Mở `M35_full_pipeline.ipynb` bằng Google Colab (upload lên Drive rồi mở bằng Colab, hoặc `File → Upload notebook`).
2. `Runtime → Change runtime type → T4 GPU`.
3. Kiểm tra ô **Bước 0** (cấu hình). Các số mặc định theo kế hoạch: base 3.000, m0val 500, pool 7.000, eval 2.000, YOLO11n ảnh 640, M0 20 epoch, fine-tune 10 epoch lr 0,001, 700 ảnh khó + 300 replay, Hard subset 30%, seed 42. **Chốt trước khi chạy và giữ nguyên đến hết.**
4. `Runtime → Run all`, hoặc chạy từng ô từ trên xuống.
5. Sau **Bước 4**, đọc báo cáo ca khó. Muốn ưu tiên nhóm nào (vd ban đêm, vật nhỏ) thì sửa `PRIORITY_TAGS` ở Bước 0, chạy lại ô Bước 0 rồi chạy tiếp từ Bước 5. Lưu ý: chỉ thay đổi trước khi fine-tune và ghi lý do vào báo cáo.

Mỗi bước **tự bỏ qua nếu đã có kết quả trên Drive**. Colab bị ngắt thì chạy lại từ đầu, notebook sẽ tiếp tục từ chỗ dở (M0 train tiếp từ `last.pt`). Muốn làm lại một bước thì xóa file kết quả tương ứng trên Drive (vd `m35/M0.pt`, `m35/outputs/hc_pool_M0/`).

Mọi bước tốn khoảng **1,5–2,5 giờ GPU** tổng cộng (ước lượng, chưa đo trên Colab thật).

## 5. Kết quả (trong `MyDrive/m35/`)
| File | Nội dung |
|---|---|
| `M0.pt`, `M_hard.pt`, `M_random.pt` | Trọng số 3 model |
| `outputs/hc_pool_M0/report.md` | Ca khó trên pool: kiểu lỗi, nhóm ca khó xếp hạng theo "lỗi vượt mức", top ảnh khó |
| `outputs/ft_sets/` | `ft_hard.txt`, `ft_random.txt`, `replay.txt`, `ft_sets_info.json` (số ảnh trùng giữa 2 tập) |
| `outputs/eval_sets/hard_subset.txt` | Hard subset (chốt bằng M0) |
| `outputs/results/results.csv` | Bảng cuối: Recall, mAP50, mAP50-95 của 3 model trên Hard subset và toàn eval |
| `outputs/results/results_per_class.csv` | AP50 và recall theo lớp |
| `outputs/hc_eval_<model>/` | Phân tích lỗi của từng model trên eval, để so nhóm ca khó nào được cải thiện |
| `runs/` | Log huấn luyện của Ultralytics |

## 6. Lỗi hay gặp
| Lỗi | Cách xử lý |
|---|---|
| `Không thấy .../m35` hoặc `Thiếu ... trong m35/scripts` | Kiểm tra lại mục 2; xem có thư mục `m35 (1)` không |
| `Chưa có m35_data.zip trên Drive: hãy đặt RAW` | Chưa làm mục 3 |
| `prepare_data.py` báo "Không tìm thấy dữ liệu" | `--src` phải trỏ tới thư mục chứa file nhãn JSON và `images/100k/...` (hoặc `train/ann`, `train/img` với bản Ninja). Chạy `--inspect` và gửi kết quả |
| `CẢNH BÁO: bỏ qua ... hộp có mã lớp ngoài 0-9` | Đang dùng model COCO gốc thay vì M0. Chỉ dùng M0/M_hard/M_random |
| Colab báo hết GPU | Chờ hôm sau hoặc chạy trên Kaggle Notebooks (đổi đường dẫn Drive) |
| `pip install dataset-tools` lỗi pandas | Không cần thư viện này; dùng `download_bdd100k.py` |

## 7. Giấy phép dữ liệu
BDD100K © The Regents of the University of California. Dùng miễn phí cho giáo dục, nghiên cứu, phi lợi nhuận; không dùng thương mại. Khi công bố kết quả phải trích dẫn: *Yu et al., "BDD100K: A Diverse Driving Dataset for Heterogeneous Multitask Learning", CVPR 2020.* Không chia sẻ lại dữ liệu mà bỏ thông báo bản quyền.
