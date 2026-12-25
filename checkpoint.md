# Checkpoint dự án

**Cập nhật:** 25/12/2026
**Thời gian dự kiến:** 21/12/2026–31/01/2027
**Tính chất:** Dự án nghiên cứu cá nhân.

## 1. Mục tiêu và trạng thái

Xây dựng một quy trình bán tự động dùng CenterPoint-Pillar để tạo hộp 3D từ LiDAR, chiếu hộp lên sáu ảnh camera và dùng SAM 2.1 với box prompt để tạo mask. Đánh giá chất lượng hộp 3D, độ nhất quán mask–box–LiDAR và thời gian sửa nhãn.

Đây là checkpoint kế hoạch. Chỉ ghi nhận đầu việc kỹ thuật là hoàn thành khi có kết quả chạy và log được lưu trong repo. Cập nhật trạng thái và liên kết tới log/kết quả sau mỗi mốc.

## 2. Quyết định phạm vi

| Hạng mục | Quyết định |
|---|---|
| Bộ dữ liệu | Chỉ nuScenes; nuScenes mini để phát triển, nuScenes validation để đánh giá 3D |
| Lớp | Ô tô, xe tải, xe xây dựng, xe buýt, rơ-moóc, rào chắn, xe máy, xe đạp, người đi bộ, cọc giao thông |
| Camera và LiDAR | CenterPoint tạo hộp 3D; hộp được chiếu lên sáu camera làm box prompt cho SAM 2.1 |
| SAM | SAM 2.1 Small tạo mask từ hộp 2D; không dùng SAM 3 hoặc Grounding DINO trong phạm vi hiện tại |
| Mốc 3D | CenterPoint-Pillar với trọng số chính thức tương thích; xác nhận nguồn và giấy phép |
| Đánh giá thời gian | 20 khung hình, hai người, đổi vai; mỗi khung chỉ được một người xử lý một lần |
| Demo | Chọn cảnh, xem nhãn ảnh và LiDAR, sửa bằng CVAT, xuất file |
| Ngoài phạm vi | Huấn luyện/tinh chỉnh mô hình, bộ dữ liệu LiDAR thứ hai, nhãn từng điểm LiDAR, tự viết công cụ sửa hộp 3D |

Hộp 3D đến trực tiếp từ CenterPoint; mask SAM 2.1 dùng để bổ sung nhãn ảnh và kiểm tra trực quan, không dùng để dựng hộp 3D.

## 3. Kế hoạch theo tuần

Các trạng thái bên dưới là trạng thái kế hoạch, không phải xác nhận tiến độ thực tế.

| Tuần | Ngày | Công việc chính | Đầu ra cần có | Trạng thái |
|---|---|---|---|---|
| 1 | 21/12–27/12 | Kiểm tra quyền truy cập SAM 2.1 và tốc độ trên Kaggle; chạy CenterPoint trên nuScenes mini; chiếu hộp LiDAR lên ảnh | Một frame có hộp 3D, mask và điểm LiDAR đã chiếu; đo tốc độ/bộ nhớ | Chưa ghi nhận trong repo |
| 2 | 28/12–03/01 | Hoàn thiện gộp sweep, biến đổi tọa độ, xuất COCO và hộp 3D; chạy thử 40 keyframe liên tiếp | Quy trình mini có kết quả và log tái lập | Chưa ghi nhận |
| 3 | 04/01–10/01 | Khóa danh sách cảnh validation; nối bộ đánh giá nuScenes; phân tích nhất quán mask–box–LiDAR | Bảng kết quả và bản nháp phân tích | Chưa ghi nhận |
| 4 | 11/01–17/01 | Phân tích lỗi theo lớp/khoảng cách; sửa lỗi ưu tiên; nối CVAT và giao diện xem | Demo chạy trên một cảnh; chốt tính năng | Chưa ghi nhận |
| 5 | 18/01–24/01 | Chạy kết quả cuối; thực hiện thử nghiệm bấm giờ; hoàn thiện demo | Bộ số liệu dùng cho báo cáo | Chưa ghi nhận |
| 6 | 25/01–31/01 | Viết báo cáo, hoàn thiện demo, slide và video dự phòng | Báo cáo, demo, slide/video | Chưa ghi nhận |

## 4. Mốc quyết định

- **Cuối tuần 1:** Nếu không tải/chạy được SAM 2.1 hoặc CenterPoint trên Kaggle, ghi rõ nguyên nhân và thu hẹp số frame trước khi đổi mô hình.
- **Cuối tuần 3:** Nếu kết quả hộp 3D chưa ổn định, bỏ phần mở rộng và thu hẹp còn ba lớp: ô tô, người đi bộ, xe máy.
- **Cuối tuần 4:** Chỉ làm phần mở rộng nếu demo cốt lõi chạy đúng hạn. Dừng mọi phần mở rộng vào 24/01.

## 5. Đánh giá và tiêu chí báo cáo

### Chất lượng nhãn

- Thử nghiệm ban đầu trên 40 keyframe liên tiếp của một cảnh nuScenes mini để kiểm tra quy trình; số liệu này không đại diện cho đánh giá chính thức.
- 3D: AP từng lớp bằng bộ đánh giá chính thức nuScenes trên 30 cảnh validation (ước tính khoảng 1.200 khung hình).
- Mask: nuScenes mini không có mask 2D ground truth; báo cáo điểm IoU SAM tự dự đoán và độ nhất quán với box/điểm LiDAR, không xem đó là Mask IoU ground truth.
- Phân tích lỗi theo lớp và khoảng cách; ghi nhận ảnh hưởng của che khuất và mật độ điểm LiDAR.
- Chỉ chỉnh tham số trên cảnh train, không dùng cảnh validation để tinh chỉnh.

### Thời gian gán nhãn

Thực hiện trên 20 khung hình. Một người gán từ đầu, người kia sửa nhãn tự động; sau đó đổi vai. Mỗi khung do đúng một người xử lý để tránh hiệu ứng nhớ nhãn. Ghi thời gian bắt đầu/kết thúc, thời gian sửa từng khung và lỗi phát hiện được. Với hai người và số khung nhỏ, chỉ báo cáo như kết quả sơ bộ, không khái quát rộng.

### Mục tiêu ban đầu

- AP ô tô và người đi bộ thấp hơn mốc tham khảo không quá 0,05.
- Sửa nhãn tự động nhanh hơn gán từ đầu ít nhất 30%.

Đây là mục tiêu đề xuất cần đánh giá lại sau khi có số liệu; không được trình bày như kết quả đã đạt. Các AP tham khảo ban đầu (người đi bộ 0,637; xe máy 0,454; ô tô 0,371; xe buýt 0,321; xe tải 0,220) cần được đối chiếu với bài báo gốc và bổ sung trích dẫn đầy đủ trước khi đưa vào báo cáo.

## 6. Tài nguyên và giả định cần xác nhận

- Dự kiến chạy SAM 2.1 và CenterPoint trên Kaggle GPU T4; tốc độ và bộ nhớ thực tế phải được đo trước khi mở rộng.
- Trọng số CenterPoint dùng trong thử nghiệm phải đúng cấu hình pillar02 và tương thích với mã; ghi lại nguồn, phiên bản và giấy phép.
- Dự toán ban đầu: nuScenes mini khoảng 4,2 GB; 2–3 phần nuScenes khoảng 9–14 GB; xác nhận dung lượng trước khi tải.
- Kiểm tra điều khoản hiện hành trước khi dùng nuScenes, SAM 2.1, CenterPoint và Kaggle. Ghi nguồn, phiên bản và điều kiện sử dụng trong báo cáo.
- Không lưu dữ liệu, trọng số mô hình hoặc token truy cập trong repo hay notebook được chia sẻ.

## 7. Rủi ro và xử lý

| Rủi ro | Cách xử lý |
|---|---|
| Vật ở xa có ít điểm LiDAR, bị che khuất | Báo cáo theo khoảng cách; nêu rõ vùng nhãn có thể sử dụng |
| Hết hạn mức GPU hoặc chạy quá chậm | Giảm bộ kiểm tra từ 30 xuống 10 cảnh; lưu kết quả để demo |
| Box 3D chiếu sai lên camera hoặc lệch thời gian | Kiểm tra chuỗi biến đổi tọa độ và timestamp trên từng sensor trước khi chạy hàng loạt |
| SAM 2.1 tạo mask kém với box prompt | Ghi nhận điểm tin cậy và độ nhất quán LiDAR–mask; yêu cầu người dùng kiểm tra nhãn |
| CVAT hiển thị sai góc xoay hộp 3D | Kiểm tra trong tuần 1; nếu không khắc phục được, thử nghiệm thời gian chỉ áp dụng cho nhãn 2D |
| Thử nghiệm thời gian nhỏ, chỉ có hai người | Trình bày là kết quả sơ bộ và mô tả giới hạn |
| Thiếu trích dẫn/không xác minh được số liệu đã công bố | Không dùng làm kết luận; tìm và ghi lại nguồn gốc trước khi viết báo cáo |

## 8. Phần mở rộng có điều kiện

Chỉ xem xét sau khi demo cốt lõi hoàn thành đúng hạn, theo thứ tự:

1. Dùng mask SAM 2.1 để hỗ trợ kiểm tra hộp CenterPoint.
2. Xếp hạng frame cần người xem trước dựa trên điểm tin cậy và độ nhất quán mask–LiDAR.
3. Mở rộng số cảnh validation nếu còn thời gian và dung lượng.

Không huấn luyện mô hình mới trong dự án sáu tuần này.

## 9. Ghi chép tiến độ

Mỗi lần chạy cần ghi ngày, phiên bản mã/mô hình, tập dữ liệu/cảnh, tham số, phần cứng, thời gian chạy và kết quả. Chỉ đưa số liệu có trong log/bảng kết quả vào báo cáo.

| Ngày | Thay đổi / thử nghiệm | Kết quả hoặc liên kết | Việc tiếp theo |
|---|---|---|---|
| 23/12/2026 | Tạo checkpoint từ kế hoạch nghiên cứu | Chưa có kết quả chạy được ghi nhận | Thực hiện kiểm tra tuần 1 |
| 25/12/2026 | Đổi hướng sang CenterPoint + SAM 2.1 box prompt | Cập nhật phạm vi và kế hoạch; chưa thêm kết quả chạy vào repo | Chạy thử 40 keyframe trên nuScenes mini |
