# Script phân tích ca khó – `hard_case_analysis.py`

Mục đích: cho M0 chạy trên một tập ảnh có nhãn, rồi xuất ra **danh sách ca model làm sai**, ghi rõ **sai kiểu gì** và **thuộc định nghĩa ca khó nào** (A1, A3–A7). Từ đó xếp hạng xem nhóm ca khó nào model sai nhiều nhất để ưu tiên sửa.

## 1. Cách chạy (Colab)
```
!pip install -q ultralytics
!python hard_case_analysis.py \
    --images /content/data/pool/images \
    --labels /content/data/pool/labels \
    --model  /content/drive/MyDrive/m35/M0.pt \
    --meta   /content/data/meta.csv \
    --objects /content/data/objects.csv \
    --out    /content/drive/MyDrive/m35/hard_case_pool
```
- Thêm `--flip` để đo A4 (bất đồng giữa ảnh gốc và ảnh lật); thời gian chạy gấp đôi.
- `--limit 200` để thử nhanh trước khi chạy cả 7.000 ảnh.
- Đã có sẵn dự đoán dạng YOLO txt (`cls cx cy w h conf`) thì dùng `--preds thư_mục` thay cho `--model`.
- `meta.csv` (image, weather, timeofday, scene) và `objects.csv` (image, idx, occluded, truncated) sẽ do script chuyển nhãn sinh ra. Không có hai file này thì script vẫn chạy, chỉ thiếu nhóm A5 và nhãn che khuất/cắt mép.
- **M0 phải là model đã train trên đúng 10 lớp BDD** (thứ tự: pedestrian, rider, car, truck, bus, train, motorcycle, bicycle, traffic light, traffic sign). Model COCO gốc sẽ bị cảnh báo và cho kết quả vô nghĩa.

## 2. Model sai kiểu gì (7 kiểu lỗi)
| Mã | Nghĩa |
|---|---|
| `FN_missed` | Bỏ sót hoàn toàn, không có hộp nào gần vật |
| `FN_wrong_class` | Có hộp đúng chỗ (IoU ≥ 0.5) nhưng sai lớp |
| `FN_poor_loc` | Có hộp đúng lớp nhưng lệch (IoU 0.1–0.5) |
| `FP_background` | Báo vật ở chỗ không có gì |
| `FP_duplicate` | Hộp thứ hai cho cùng một vật |
| `FP_wrong_class` | Mặt kia của `FN_wrong_class` (hộp đúng chỗ, sai lớp) |
| `FP_poor_loc` | Mặt kia của `FN_poor_loc` |

Một lỗi sai lớp được đếm ở cả FN và FP, giống cách tính mAP.

## 3. Các định nghĩa ca khó được gắn tự động
| Mã | Gắn cho | Điều kiện |
|---|---|---|
| A1 | ảnh | Điểm khó = FN + 0.5×FP (cột `hardness`) |
| A3:uncertain | ảnh | ≥ 3 hộp có conf 0.3–0.6 |
| A4:flip_disagree | ảnh | ≥ 30% hộp không khớp giữa ảnh gốc và ảnh lật (cần `--flip`) |
| A5:night / rainy / foggy / snowy / … | ảnh | Theo thuộc tính BDD trong `meta.csv` |
| A6:small | vật | Cạnh hộp (căn bậc hai diện tích) < 32 px |
| A6:occluded / truncated | vật | Theo thuộc tính BDD trong `objects.csv` |
| A6:rare_class | vật | Lớp chiếm < 2% số vật |
| A6:crowded | ảnh | Số vật nằm trong top 10% |
| A7:weak_class | vật | 3 lớp có recall thấp nhất (hoặc tự chỉ định bằng `--weak-classes`) |

Chưa có: A2 (cần tính loss từng ảnh) và A8 (kết hợp). A8 có thể tự ghép từ các cột trong `hardness_per_image.csv` sau khi nhóm chốt trọng số.

## 4. File đầu ra
- **`report.md`**: đọc file này trước. Bảng 1 xếp hạng các nhóm ca khó theo **lỗi vượt mức**, tức là nếu model làm nhóm đó tốt bằng mức trung bình thì bớt được bao nhiêu vật bị sót. Nhóm đứng đầu là nhóm nên ưu tiên sửa.
- `summary_by_definition.csv`: số liệu đầy đủ của bảng 1 (số vật, bị sót, tỉ lệ sót, hệ số so với trung bình, % tổng lỗi).
- `errors_objects.csv`: mỗi dòng một lỗi, kèm kiểu lỗi, lớp thật/lớp đoán, kích thước, nhãn ca khó, tọa độ hộp (để vẽ lại kiểm tra).
- `hardness_per_image.csv`: mỗi ảnh một dòng, đã sắp theo điểm khó giảm dần, kèm kiểu lỗi chính và nhãn ca khó. Dùng trực tiếp để lấy top 700 ở Bước 5.
- `summary_by_class.csv`, `confusion.csv`: recall theo lớp và các cặp lớp hay bị nhầm.

## 5. Gợi ý dùng kết quả trong M35
1. Chạy trên **mining pool** (7.000 ảnh) bằng M0, đọc `report.md` để chốt nhóm ca khó ưu tiên (vd ban đêm + vật nhỏ).
2. Chọn 700 ảnh khó theo một trong hai cách, và **chốt ở Bước 0**:
   - Lấy top 700 theo `hardness` (cách gốc, A1).
   - Hoặc lọc ảnh thuộc nhóm ưu tiên rồi lấy top theo `hardness` trong nhóm đó (A1 + A5/A6).
3. Chạy lại script trên **Eval set** cho M0, M_hard, M_random. So bảng 1 giữa 3 model để thấy nhóm ưu tiên có giảm lỗi thật không. Kết quả này đưa thẳng vào báo cáo.
