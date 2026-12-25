# Camera–LiDAR Auto-Labeling

Dự án cá nhân nghiên cứu quy trình tạo nhãn bán tự động cho dữ liệu lái xe: CenterPoint phát hiện vật thể và tạo hộp 3D từ LiDAR; hộp được chiếu lên sáu ảnh camera làm box prompt cho SAM 2.1 tạo mask. Mục tiêu là đánh giá chất lượng nhãn và đo thời gian người dùng cần để sửa nhãn tự động so với gán nhãn từ đầu.

> **Trạng thái:** Đang trong giai đoạn nghiên cứu và triển khai. Kế hoạch dự kiến từ **21/12/2026 đến 31/01/2027**. Các kết quả và tính năng chỉ được xem là hoàn thành khi có dữ liệu chạy thực tế được ghi lại.

## Câu hỏi nghiên cứu

1. CenterPoint tạo hộp 3D chính xác đến đâu, và hiệu năng thay đổi thế nào theo lớp và khoảng cách?
2. Mask SAM 2.1 từ box prompt chiếu lên camera nhất quán đến mức nào với hộp 3D và điểm LiDAR?
3. Sửa nhãn tự động có giảm thời gian gán nhãn so với gán từ đầu không?

## Phạm vi

- **Dữ liệu:** nuScenes; dùng nuScenes mini để phát triển, sau đó đánh giá trên các cảnh validation đã chọn.
- **Lớp mục tiêu:** ô tô, xe tải, xe xây dựng, xe buýt, rơ-moóc, rào chắn, xe máy, xe đạp, người đi bộ và cọc giao thông.
- **Nhãn LiDAR:** hộp 3D do CenterPoint-Pillar dự đoán từ tối đa 10 sweep LiDAR.
- **Nhãn camera:** hộp 3D được chiếu lên sáu camera; SAM 2.1 dùng hộp 2D làm prompt để tạo mask.
- **Đánh giá:** chất lượng hộp 3D, độ nhất quán mask–box–LiDAR, phân tích lỗi và thời gian sửa nhãn.
- **Demo dự kiến:** chọn cảnh, xem nhãn trên ảnh và LiDAR, sửa trong CVAT, rồi xuất kết quả.

Không huấn luyện hoặc tinh chỉnh mô hình, không gán nhãn từng điểm LiDAR và không tự xây công cụ sửa hộp 3D. Hộp 3D đến từ CenterPoint; mask ảnh không được dùng để dựng hộp 3D trong pipeline này. Mục tiêu là một quy trình có người kiểm tra, không phải dùng nhãn tự động như nhãn chuẩn.

## Quy trình dự kiến

1. Đọc tối đa 10 sweep LiDAR và biến đổi chúng về hệ tọa độ của sweep hiện tại.
2. Chạy CenterPoint-Pillar để dự đoán hộp 3D và lọc theo ngưỡng điểm tin cậy.
3. Chiếu hộp 3D lên sáu camera, dùng từng hộp 2D làm box prompt cho SAM 2.1.
4. Chiếu điểm LiDAR lên ảnh để kiểm tra độ nhất quán giữa mask, hộp 3D và điểm ảnh.
5. Xuất hộp 3D, mask COCO, ảnh tổng hợp sáu camera + BEV, video để xem/sửa nhãn.
6. Đánh giá chất lượng, phân tích lỗi và đo thời gian sửa nhãn.

## Cấu trúc repository

```text
configs/       Dataset, checkpoint, SAM 2.1 và tham số thực nghiệm
src/           Đọc nuScenes, hình học, CenterPoint, SAM 2.1, pipeline và metric pilot
notebooks/     Cài môi trường, kiểm tra dữ liệu, chạy pipeline
docs/          Kế hoạch, experiment log và phân tích kết quả tham khảo
```

`configs/grounding_dino_config.yaml` đã được thay bằng `configs/sam2_config.yaml`; Grounding DINO không thuộc pipeline hiện tại.

## Chạy trên Kaggle

1. Bật Internet và GPU T4, thêm dataset `aadimator/nuscenes-mini` vào Input.
2. Mở và chạy lần lượt `notebooks/00_environment_setup.ipynb`, `01_nuscenes_data_exploration.ipynb`, rồi `02_centerpoint_sam2_pipeline.ipynb`.
3. Nếu notebook được mở riêng lẻ, notebook setup sẽ clone nhánh `switch-to-centerpoint-sam2`. Sau khi thay đổi đã merge, có thể đổi notebook sang nhánh `main`.
4. Kết quả được ghi vào `/kaggle/working/centerpoint_sam2`; notebook pipeline đóng gói thành ZIP để tải xuống.

Notebook cài `transformers>=5.0` và `pycocotools`. Nếu đã import Transformers trước khi cài hoặc nâng cấp, restart Kaggle session trước khi chạy lại. CenterPoint checkpoint tải từ URL cấu hình và được nạp strict; SAM 2.1 tải từ Hugging Face.

## Đánh giá

- **Thử nghiệm ban đầu:** chạy 40 keyframe liên tiếp của một cảnh nuScenes mini; các chỉ số trên tập nhỏ này chỉ dùng để kiểm tra quy trình, không phải kết quả nuScenes chính thức.
- **3D:** đánh giá AP từng lớp bằng bộ đánh giá chính thức nuScenes trên các cảnh validation đã chọn. Chỉ dùng cảnh train để chỉnh tham số.
- **Mask:** nuScenes mini không có mask 2D ground truth; báo cáo điểm IoU SAM tự dự đoán và độ nhất quán với box/điểm LiDAR, không gọi đây là Mask IoU ground truth.
- **Phân tích lỗi:** tách theo lớp và khoảng cách; báo rõ giới hạn do vật thể xa, che khuất hoặc thiếu điểm LiDAR.
- **Thời gian:** 20 khung hình; một người gán từ đầu, người còn lại sửa nhãn tự động, sau đó đổi vai. Không người nào xử lý cùng một khung hai lần.

Mục tiêu ban đầu để xem xét: AP của ô tô và người đi bộ không thấp hơn mốc tham khảo quá 0,05, và sửa nhãn nhanh hơn ít nhất 30%. Đây là mục tiêu đề xuất, không phải kết quả đã đạt hay ngưỡng đã được xác nhận. Thử nghiệm thời gian với hai người chỉ cho kết quả sơ bộ.

## Dữ liệu, mô hình và tài nguyên

| Thành phần | Vai trò | Ghi chú dự kiến |
|---|---|---|
| nuScenes mini | Phát triển và kiểm thử | Thử nghiệm ban đầu trên 40 keyframe liên tiếp |
| nuScenes | Đánh giá 3D | Dự kiến tải 2–3 phần dữ liệu cần thiết; xác nhận dung lượng trước khi tải |
| CenterPoint-Pillar | Phát hiện hộp 3D | Dùng trọng số chính thức tương thích; xác nhận nguồn và giấy phép |
| SAM 2.1 Small | Tạo mask từ box prompt | Dự kiến chạy trên Kaggle GPU T4; xác nhận quyền truy cập, phần cứng và điều khoản sử dụng |
| CVAT Community | Xem và sửa nhãn | Dự kiến chạy cục bộ bằng Docker |

Thử nghiệm tham chiếu dùng Kaggle với GPU T4 và Internet bật. Đo tốc độ/bộ nhớ thực tế trước khi mở rộng số cảnh. Có thể dùng RTX 3060 6 GB cho phát triển khi phù hợp với bộ nhớ của mô hình.

**Giấy phép và dữ liệu:** Trước khi tải hoặc sử dụng, cần đọc điều khoản hiện hành của nuScenes, từng mô hình và nền tảng chạy. Chỉ dùng dữ liệu/mô hình theo đúng điều khoản, không đưa dữ liệu, trọng số mô hình hoặc token truy cập vào Git. Mọi số liệu về dung lượng, khả năng truy cập và giấy phép là ước tính cần xác nhận trước khi bắt đầu đánh giá.

## Kế hoạch và tiến độ

Kế hoạch sáu tuần, đầu ra từng tuần, rủi ro và các mốc quyết định được theo dõi trong [`checkpoint.md`](checkpoint.md). Phạm vi bổ sung chỉ bắt đầu nếu demo cốt lõi hoàn thành đúng hạn; mọi phần bổ sung dừng ngày 24/01/2027.

## Sản phẩm dự kiến

- Báo cáo phương pháp, kết quả, phân tích lỗi và giới hạn.
- Demo xem/sửa nhãn bằng CVAT và xuất file.
- Mã nguồn cùng hướng dẫn chạy lại trên nuScenes mini.
- Slide và video dự phòng cho demo.

## Tài liệu tham khảo

Các con số tham khảo ban đầu cần được đối chiếu với bài báo gốc và bổ sung trích dẫn đầy đủ trước khi sử dụng trong báo cáo hoặc kết luận.
