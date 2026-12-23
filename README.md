# Camera–LiDAR Auto-Labeling

Dự án cá nhân nghiên cứu quy trình tạo nhãn bán tự động cho dữ liệu lái xe: phát hiện và phân đoạn vật thể trên ảnh camera, sau đó dùng mask để chọn điểm LiDAR và dựng hộp 3D. Mục tiêu là so sánh chất lượng nhãn và đo thời gian người dùng cần để sửa nhãn tự động so với gán nhãn từ đầu.

> **Trạng thái:** Đang trong giai đoạn nghiên cứu và triển khai. Kế hoạch dự kiến từ **21/12/2026 đến 31/01/2027**. Các kết quả và tính năng chỉ được xem là hoàn thành khi có dữ liệu chạy thực tế được ghi lại.

## Câu hỏi nghiên cứu

1. Nhãn tự động chính xác đến đâu, và hiệu năng thay đổi thế nào theo lớp và khoảng cách?
2. SAM 3 có tốt hơn Grounding DINO + SAM 2 khi phần còn lại của quy trình được giữ nguyên không?
3. Sửa nhãn tự động có giảm thời gian gán nhãn so với gán từ đầu không?

## Phạm vi

- **Dữ liệu:** nuScenes; dùng nuScenes mini để phát triển, các cảnh validation đã chọn để đánh giá 3D, và nuImages để đánh giá nhãn 2D.
- **Lớp mục tiêu:** ô tô, xe tải, xe buýt, người đi bộ và xe máy.
- **Nhãn camera:** hộp 2D và mask.
- **Nhãn LiDAR:** hộp 3D tạo từ điểm LiDAR được mask camera chọn lọc.
- **So sánh:** SAM 3 và Grounding DINO + SAM 2; CenterPoint là mốc tham chiếu 3D.
- **Đánh giá thời gian:** thử nghiệm có bấm giờ trên 20 khung hình, với hai người tham gia và đổi vai.
- **Demo dự kiến:** chọn cảnh, xem nhãn trên ảnh và LiDAR, sửa trong CVAT, rồi xuất kết quả.

Không huấn luyện hoặc tinh chỉnh mô hình, không gán nhãn từng điểm LiDAR và không tự xây công cụ sửa hộp 3D. Mục tiêu là một quy trình có người kiểm tra, không phải dùng nhãn tự động như nhãn chuẩn.

## Quy trình dự kiến

1. Chọn ảnh camera và lượt quét LiDAR tương ứng.
2. Chạy một trong hai phương án tìm vật thể trên ảnh: SAM 3, hoặc Grounding DINO + SAM 2.
3. Lưu hộp 2D và mask theo định dạng trao đổi chung.
4. Chiếu điểm LiDAR lên ảnh, dùng mask để lấy điểm thuộc vật thể, rồi dựng hộp 3D.
5. Xuất nhãn theo định dạng đánh giá nuScenes và định dạng có thể xem/sửa trong CVAT.
6. Đánh giá chất lượng, phân tích lỗi và đo thời gian sửa nhãn.

Trong phép so sánh hai phương án ảnh, chỉ thay mô-đun tìm/phân đoạn vật thể; dữ liệu, bước dựng hộp 3D và cách đánh giá cần được giữ giống nhau.

## Đánh giá

- **3D:** AP từng lớp bằng bộ đánh giá chính thức của nuScenes trên 30 cảnh validation (ước tính khoảng 1.200 khung hình). Chỉ dùng cảnh train để chỉnh tham số.
- **2D:** AP hộp và mask trên nuImages.
- **Phân tích lỗi:** tách theo lớp và khoảng cách; báo rõ giới hạn do vật thể xa, che khuất hoặc thiếu điểm LiDAR.
- **Thời gian:** 20 khung hình; một người gán từ đầu, người còn lại sửa nhãn tự động, sau đó đổi vai. Không người nào xử lý cùng một khung hai lần.

Mục tiêu ban đầu để xem xét: AP của ô tô và người đi bộ không thấp hơn mốc tham khảo quá 0,05, và sửa nhãn nhanh hơn ít nhất 30%. Đây là mục tiêu đề xuất, không phải kết quả đã đạt hay ngưỡng đã được xác nhận. Thử nghiệm thời gian với hai người chỉ cho kết quả sơ bộ.

## Dữ liệu, mô hình và tài nguyên

| Thành phần | Vai trò | Ghi chú dự kiến |
|---|---|---|
| nuScenes mini | Phát triển và kiểm thử | Khoảng 4,2 GB |
| nuScenes | Đánh giá 3D | Dự kiến tải 2–3 phần dữ liệu cần thiết, khoảng 9–14 GB |
| nuImages | Đánh giá 2D | Khoảng 17 GB; bản mini khoảng 0,1 GB |
| SAM 3 | Phương án phân đoạn ảnh thứ nhất | Dự kiến chạy trên Kaggle; cần xác nhận quyền truy cập, yêu cầu phần cứng và điều khoản sử dụng |
| Grounding DINO + SAM 2 | Phương án so sánh và dự phòng | Thử bản nhỏ trên RTX 3060; chạy tuần tự nếu cần |
| CenterPoint | Mốc tham chiếu 3D | Dùng dự đoán có sẵn nếu tìm được và xác nhận được giấy phép |
| CVAT Community | Xem và sửa nhãn | Dự kiến chạy cục bộ bằng Docker |

Máy phát triển dự kiến có RTX 3060 6 GB. Ước tính bộ nhớ cho SAM 3 vượt quá mức này, nên thử nghiệm SAM 3 được dự kiến chạy trên GPU Kaggle; Grounding DINO + SAM 2 sẽ được kiểm tra trên Kaggle để giữ điều kiện so sánh gần tương đương. Giới hạn GPU thực tế và tốc độ cần được đo ở tuần đầu.

**Giấy phép và dữ liệu:** Trước khi tải hoặc sử dụng, cần đọc điều khoản hiện hành của nuScenes, nuImages, từng mô hình và nền tảng chạy. Chỉ dùng dữ liệu/mô hình theo đúng điều khoản, không đưa dữ liệu, trọng số mô hình hoặc token truy cập vào Git. Mọi số liệu về dung lượng, khả năng truy cập và giấy phép trong bảng là ước tính cần xác nhận trước khi bắt đầu đánh giá.

## Kế hoạch và tiến độ

Kế hoạch sáu tuần, đầu ra từng tuần, rủi ro và các mốc quyết định được theo dõi trong [`checkpoint.md`](checkpoint.md). Phạm vi bổ sung chỉ bắt đầu nếu demo cốt lõi hoàn thành đúng hạn; mọi phần bổ sung dừng ngày 24/01/2027.

## Sản phẩm dự kiến

- Báo cáo phương pháp, kết quả, phân tích lỗi và giới hạn.
- Demo xem/sửa nhãn bằng CVAT và xuất file.
- Mã nguồn cùng hướng dẫn chạy lại trên nuScenes mini.
- Slide và video dự phòng cho demo.

## Tài liệu tham khảo

Các con số tham khảo ban đầu được trích từ nội dung kế hoạch nghiên cứu. Cần bổ sung thông tin thư mục và liên kết bài báo gốc trước khi sử dụng các con số đó trong báo cáo hoặc kết luận.
