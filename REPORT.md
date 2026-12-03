# Báo cáo Day 19 · Active learning

Giữ các đề mục và điền nội dung vào từng chỗ trống. Nếu chưa có dữ liệu, điền `N/A` và lý do. Giữ thông tin cá nhân ngoài báo cáo.

## 1. Dữ liệu

- **Weight khởi tạo**: `yolo26n.pt` (dùng thống nhất cho baseline và các vòng train).
- **Số ảnh test và số box theo từng lớp** (`car`, `truck`, `pedestrian`): 30 ảnh test; ground truth theo kết quả đánh giá là 78 box `car`, 10 box `truck` và 8 box `pedestrian` (96 box theo tổng ba lớp).
- **Cách tôi chọn 20 ảnh vòng 0 và lý do**: Tạo danh sách bằng chế độ random với seed `42`, đúng 20 ID không trùng trong pool. Các ảnh được lấy từ 7 đoạn ghi khác nhau (R01, R02, R03, R07, R08, R09, R10), giúp vòng 0 đa dạng theo cảnh quay/thời điểm thay vì tập trung vào một đoạn ghi.
- **Quy ước tôi tự thêm khi gán nhãn**: Không phát hiện thêm quy ước tùy chỉnh ngoài hướng dẫn gán nhãn trong dự án. Các box được giữ/lấy theo nhãn test và các nhãn train đã chốt; các box nhỏ hoặc vật bị che khuất được xử lý theo tiêu chí của guideline thay vì tạo quy tắc bổ sung riêng.

## 2. Kết quả từng phase

Dán bảng từ `results/summary.md` sau khi chạy `python3 tools/al.py summary`.

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.828 | 0.816 | 0.833 | 0.825 | 0.893 | 0.762 | 0.828 |
| round0 | 20 | 0.793 | 0.757 | 0.875 | 0.812 | 0.936 | 0.733 | 0.708 |
| round1 | 35 | 0.845 | 0.770 | 0.906 | 0.833 | 0.932 | 0.853 | 0.750 |
| round2 | 50 | 0.791 | 0.775 | 0.896 | 0.831 | 0.937 | 0.678 | 0.757 |

## 3. Từng vòng active learning

Dùng số ảnh trong `selections/roundN.txt` làm mẫu số. Lấy số box từ `labels/roundN.edits.json`. Nếu còn ảnh chưa duyệt, ghi lý do.

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 64 giữ / 1 chỉnh / 1 đổi lớp / 8 thêm / 6 xóa | `d19_216.jpg` (uncertainty 0.944), `d19_129.jpg` (0.898): điểm bất định cao, model có nhiều dự đoán hoặc dự đoán gần ngưỡng 0,5. |
| round2 | 15 / 15 | 40 giữ / 1 chỉnh / 2 đổi lớp / 8 thêm / 8 xóa | `d19_012.jpg` (0.949), `d19_093.jpg` (0.830): các ảnh thuộc danh sách model chọn có độ bất định cao, cho thấy model chưa tự tin ở box hoặc lớp đối với ảnh này. |

Nếu đã hoàn thành vòng 3, thêm một dòng vào bảng.

## 4. Phân tích

- **So sánh model sau train với baseline COCO** (dùng AP50 theo từng lớp nếu có): Ở vòng 1, model đạt mAP50 cao nhất là 0.845, tăng 0.017 so với baseline 0.828. AP50 tăng ở `car` từ 0.893 lên 0.932 và `truck` từ 0.762 lên 0.853, nhưng `pedestrian` giảm từ 0.828 xuống 0.750. Sang round2, mAP50 giảm xuống 0.791 và AP50 `truck` giảm mạnh xuống 0.678, dù `car` đạt cao nhất ở 0.937; kết quả round1 vì vậy là checkpoint tốt nhất theo mAP50.
- Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao?: `truck` cải thiện nhiều nhất ở vòng 1 (AP50 0.853, tăng 0.091 so với baseline), có thể do vòng train bổ sung các mẫu truck đa dạng. `truck` cũng là lớp kém nhất ở round2 (0.678) và có nhiều FP/box khó phân biệt, cho thấy thêm 15 ảnh không chắc giúp lớp này và có thể làm thiên lệch hoặc overfit. `pedestrian` chỉ đạt tối đa 0.757 ở round2, nên số lượng ground truth ít (8 box) và kích thước/dáng đứng nhỏ làm lớp này khó ổn định.
- **Lỗi theo ID ảnh** (một ví dụ bỏ sót và một ví dụ nhận nhầm nếu có, kèm giả thuyết cho từng lỗi): Với round2, `d19_068.jpg` bỏ sót ít nhất một ground-truth `car` (cũng xuất hiện trong danh sách FN) và có thể là xe nhỏ/cạnh khung hình. Ví dụ nhận nhầm rõ là `d19_035.jpg`: model dự đoán một `car` ở conf 0.591 nhưng ảnh test không có ground-truth tương ứng; giả thuyết là nền có hình dạng hoặc kết cấu giống xe ở vùng dự đoán. Nếu các box hoặc FP được lọc theo loạt dự đoán cao hơn thì phân tích nên xem lại preview và IoU, nhưng kết quả ở độ tin cậy 0.25 vẫn cho thấy hai loại lỗi nêu trên.
- Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0? Ở vòng 0 ảnh được lấy ngẫu nhiên bằng seed `42` để phủ nhiều đoạn ghi. Ở vòng 1 và 2, danh sách do model sinh ra tập trung vào ảnh có độ bất định cao theo công thức của pipeline; các ID ở hai vòng này bao gồm cảnh model dự đoán box gần độ tin cậy 0,5, thay vì phân bố ngẫu nhiên. Phương pháp này có khả năng hiệu quả hơn cho phần model còn yếu, nhưng ảnh bất định có thể là nhiễu, che khuất hoặc dự đoán sai sớm.

Tìm dự đoán theo ID trong `results/roundN/test_predictions.csv`. Trong `preview.jpg`, box xanh là nhãn test và box đỏ là dự đoán. CSV và preview chỉ hiện dự đoán có độ tin cậy từ 0,25. AP50 còn tính dự đoán dưới ngưỡng này.

Nếu `fn = 0` (bỏ sót) hoặc `fp = 0` (nhận nhầm) trong `metrics.json`, ghi `N/A` cho loại lỗi tương ứng, ví dụ `N/A (FP = 0)`.

## 5. Giới hạn

- Bộ test 30 ảnh từ ba đoạn ghi giới hạn cách tôi diễn giải kết quả như thế nào? Bộ test có 30 ảnh và ground truth theo ba lớp; độ lớn mẫu nhỏ, đặc biệt chỉ 10 box truck và 8 box pedestrian, nên mAP50/AP50 dao động mạnh vì vài sai khác đã làm thay đổi đáng kể. Ngoài ra dữ liệu tập trung theo ba đoạn ghi nên kết quả chủ yếu phản ánh phân phối thời tiết, góc quay và cảnh tương tự trong tập lab, chưa đại diện cho mọi điều kiện giao thông ngoài thực tế.
- Tôi dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ? Tôi dừng ở round2 vì đã hoàn thành 15/15 ảnh vòng 2 và có kết quả train cuối cùng; round1 là mô hình tốt nhất theo mAP50 nhưng round2 không được lựa chọn làm checkpoint tốt hơn. Nếu có thêm hai giờ, tôi sẽ giữ round1 là mô hình candidate chính để kiểm tra kỹ lỗi, chạy vòng 3 với prelabel hiện có (nếu danh sách còn hợp lệ), xem kết quả trên cùng test và so sánh để quyết định checkpoint cuối dựa trên round1/round3 thay vì suy ra xu hướng chỉ từ round2.
