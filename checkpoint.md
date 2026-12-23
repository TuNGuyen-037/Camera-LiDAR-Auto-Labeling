# Checkpoint dự án

**Cập nhật:** 23/12/2026
**Thời gian dự kiến:** 21/12/2026–31/01/2027
**Tính chất:** Dự án nghiên cứu cá nhân.

## 1. Mục tiêu và trạng thái

Xây dựng một quy trình bán tự động dùng mô hình ảnh để tạo hộp 2D và mask, kết hợp điểm LiDAR để dựng hộp 3D; so sánh hai phương án mô hình ảnh và đo thời gian sửa nhãn.

Đây là checkpoint khởi tạo từ kế hoạch. Chưa có bằng chứng thực nghiệm được ghi nhận trong repo, vì vậy không đánh dấu các đầu việc kỹ thuật là đã hoàn thành. Cập nhật trạng thái và liên kết tới log/kết quả sau mỗi mốc.

## 2. Quyết định phạm vi

| Hạng mục | Quyết định |
|---|---|
| Bộ dữ liệu | Chỉ nuScenes; nuScenes mini để phát triển, nuScenes validation để đánh giá 3D, nuImages để đánh giá 2D |
| Lớp | Ô tô, xe tải, xe buýt, người đi bộ, xe máy |
| Camera và LiDAR | Một quy trình: mô hình tạo mask trên ảnh, mask chọn điểm LiDAR để dựng hộp 3D |
| So sánh | SAM 3 và Grounding DINO + SAM 2; giữ nguyên dữ liệu và các bước sau mô-đun ảnh |
| Mốc 3D | CenterPoint, nếu tìm được dự đoán phù hợp và xác nhận được nguồn/giấy phép |
| Đánh giá thời gian | 20 khung hình, hai người, đổi vai; mỗi khung chỉ được một người xử lý một lần |
| Demo | Chọn cảnh, xem nhãn ảnh và LiDAR, sửa bằng CVAT, xuất file |
| Ngoài phạm vi | Huấn luyện/tinh chỉnh mô hình, bộ dữ liệu LiDAR thứ hai, nhãn từng điểm LiDAR, tự viết công cụ sửa hộp 3D |

## 3. Kế hoạch theo tuần

Các trạng thái bên dưới là trạng thái kế hoạch tại thời điểm tạo checkpoint, không phải xác nhận tiến độ thực tế.

| Tuần | Ngày | Công việc chính | Đầu ra cần có | Trạng thái |
|---|---|---|---|---|
| 1 | 21/12–27/12 | Thử quyền truy cập và tốc độ SAM 3 trên Kaggle; tải dữ liệu; chiếu LiDAR lên ảnh; thử nhập hộp 3D vào CVAT | Một khung hình có mask và điểm LiDAR khớp; ước tính tốc độ/bộ nhớ | Chưa ghi nhận |
| 2 | 28/12–03/01 | Dựng hộp 3D từ mask và điểm LiDAR; nối bộ đánh giá nuScenes và đánh giá 2D nuImages | Quy trình chạy từ ảnh tới hộp 3D, có điểm số đầu tiên | Chưa ghi nhận |
| 3 | 04/01–10/01 | Thêm Grounding DINO + SAM 2; lấy dự đoán CenterPoint; khóa danh sách 30 cảnh | Bảng so sánh ba phương án, bản nháp | Chưa ghi nhận |
| 4 | 11/01–17/01 | Phân tích lỗi theo lớp/khoảng cách; sửa lỗi ưu tiên; nối CVAT và giao diện xem | Demo chạy trên một cảnh; chốt tính năng | Chưa ghi nhận |
| 5 | 18/01–24/01 | Chạy kết quả cuối; thực hiện thử nghiệm bấm giờ; hoàn thiện demo | Bộ số liệu dùng cho báo cáo | Chưa ghi nhận |
| 6 | 25/01–31/01 | Viết báo cáo, hoàn thiện demo, slide và video dự phòng | Báo cáo, demo, slide/video | Chưa ghi nhận |

## 4. Mốc quyết định

- **Cuối tuần 1:** Nếu chưa có quyền truy cập SAM 3 hoặc Kaggle không chạy được, chuyển Grounding DINO + SAM 2 thành phương án chính.
- **Cuối tuần 3:** Nếu kết quả hộp 3D chưa ổn định, bỏ toàn bộ phần mở rộng và thu hẹp còn ba lớp: ô tô, người đi bộ, xe máy.
- **Cuối tuần 4:** Chỉ làm phần mở rộng nếu demo cốt lõi chạy đúng hạn. Dừng mọi phần mở rộng vào 24/01.

## 5. Đánh giá và tiêu chí báo cáo

### Chất lượng nhãn

- 3D: AP từng lớp bằng bộ đánh giá chính thức nuScenes trên 30 cảnh validation (ước tính khoảng 1.200 khung hình).
- 2D: AP hộp và mask trên nuImages.
- Phân tích lỗi theo lớp và khoảng cách; ghi nhận ảnh hưởng của che khuất và mật độ điểm LiDAR.
- Chỉ chỉnh tham số trên cảnh train, không dùng cảnh validation để tinh chỉnh.

### Thời gian gán nhãn

Thực hiện trên 20 khung hình. Một người gán từ đầu, người kia sửa nhãn tự động; sau đó đổi vai. Mỗi khung do đúng một người xử lý để tránh hiệu ứng nhớ nhãn. Ghi thời gian bắt đầu/kết thúc, thời gian sửa từng khung và lỗi phát hiện được. Với hai người và số khung nhỏ, chỉ báo cáo như kết quả sơ bộ, không khái quát rộng.

### Mục tiêu ban đầu

- AP ô tô và người đi bộ thấp hơn mốc tham khảo không quá 0,05.
- Sửa nhãn tự động nhanh hơn gán từ đầu ít nhất 30%.

Đây là mục tiêu đề xuất cần đánh giá lại sau khi có số liệu; không được trình bày như kết quả đã đạt. Các AP tham khảo ban đầu (người đi bộ 0,637; xe máy 0,454; ô tô 0,371; xe buýt 0,321; xe tải 0,220) cần được đối chiếu với bài báo gốc và bổ sung trích dẫn đầy đủ trước khi đưa vào báo cáo.

## 6. Tài nguyên và giả định cần xác nhận

- Máy phát triển: RTX 3060 6 GB; dự kiến dùng Kaggle cho SAM 3 và phép so sánh chính thức với Grounding DINO + SAM 2.
- Thử nghiệm chỉ trên ảnh, không xử lý video; tốc độ và bộ nhớ phải được đo trong tuần 1.
- Dự toán ban đầu: nuScenes mini khoảng 4,2 GB; 2–3 phần nuScenes khoảng 9–14 GB; nuImages khoảng 17 GB (bản mini khoảng 0,1 GB).
- Kiểm tra điều khoản hiện hành trước khi dùng nuScenes, nuImages, SAM 3, Grounding DINO, SAM 2, CenterPoint và Kaggle. Ghi nguồn, phiên bản và điều kiện sử dụng trong báo cáo.
- Không lưu dữ liệu, trọng số mô hình hoặc token truy cập trong repo hay notebook được chia sẻ.

## 7. Rủi ro và xử lý

| Rủi ro | Cách xử lý |
|---|---|
| Vật ở xa có ít điểm LiDAR, bị che khuất | Báo cáo theo khoảng cách; nêu rõ vùng nhãn có thể sử dụng |
| Hết hạn mức GPU hoặc chạy quá chậm | Giảm bộ kiểm tra từ 30 xuống 10 cảnh; lưu kết quả để demo |
| CVAT hiển thị sai góc xoay hộp 3D | Kiểm tra trong tuần 1; nếu không khắc phục được, thử nghiệm thời gian chỉ áp dụng cho nhãn 2D |
| Thử nghiệm thời gian nhỏ, chỉ có hai người | Trình bày là kết quả sơ bộ và mô tả giới hạn |
| Thiếu trích dẫn/không xác minh được số liệu đã công bố | Không dùng làm kết luận; tìm và ghi lại nguồn gốc trước khi viết báo cáo |

## 8. Phần mở rộng có điều kiện

Chỉ xem xét sau khi demo cốt lõi hoàn thành đúng hạn, theo thứ tự:

1. Dùng mask SAM 3 để kiểm tra hộp CenterPoint.
2. Xếp hạng khung hình cần người xem trước dựa trên bất đồng giữa hai phương án.
3. Thử tên lớp mở trên ảnh đường phố tự chụp; chỉ đánh giá 2D và làm mờ mặt/biển số.
4. Gộp nhiều lượt quét LiDAR nếu còn thời gian và dung lượng.

Không huấn luyện mô hình mới trong dự án sáu tuần này.

## 9. Ghi chép tiến độ

Mỗi lần chạy cần ghi ngày, phiên bản mã/mô hình, phương án, tập dữ liệu/cảnh, tham số, phần cứng, thời gian chạy và kết quả. Chỉ đưa số liệu có trong log/bảng kết quả vào báo cáo.

| Ngày | Thay đổi / thử nghiệm | Kết quả hoặc liên kết | Việc tiếp theo |
|---|---|---|---|
| 23/12/2026 | Tạo checkpoint từ kế hoạch nghiên cứu | Chưa có kết quả chạy được ghi nhận | Thực hiện kiểm tra tuần 1 |
