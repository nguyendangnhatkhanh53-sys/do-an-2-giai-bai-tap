# Báo cáo thực nghiệm tự động trên 30 ảnh đề bài (`test.py`)

## 1. Bảng tổng hợp Độ chính xác, Thời gian chạy & Tỉ lệ tìm nguồn

| Chỉ số đánh giá | Kết quả |
|---|---:|
| Số lượng ảnh kiểm thử | 30 ảnh |
| Độ chính xác ký tự OCR — Trước OpenCV (`1 - CER`) | 87.23% |
| Độ chính xác ký tự OCR — Sau OpenCV (`1 - CER`) | 89.09% |
| Độ chính xác từ OCR — Trước OpenCV (`1 - WER`) | 73.09% |
| Độ chính xác từ OCR — Sau OpenCV (`1 - WER`) | 78.39% |
| Độ phủ từ khóa cốt lõi (`Keyword Recall`) | 89.08% |
| Tỉ lệ loại bỏ nhiễu trắc nghiệm A/B/C/D | 80.00% |
| Chế độ tìm kiếm (`tool3_search.py`) | `fallback_study_links` |
| **Tỉ lệ tìm nguồn đạt chuẩn** | **96.67%** |
| Tỉ lệ khớp Top-1 / Top-3 thực tế | Chưa đo live (thêm `SERPER_API_KEY` hoặc chạy `--verify-web`) |
| Tỉ lệ xuất hiện nguồn học tập uy tín | 96.67% |

## 2. Thời gian chạy trung bình mỗi bước (giây / ảnh)

| Bước trong Pipeline | Thời gian trung bình (s) |
|---|---:|
| 1. Tiền xử lý OpenCV (`preprocess.py`) | 0.0106 s |
| 2. Nhận diện chữ OCR (`tool1_ocr.py`) | 1.1091 s |
| 3. Làm sạch & tách từ khóa (`tool2_keywords.py`) | 0.0000 s |
| 4. Tìm kiếm lời giải (`tool3_search.py`) | 0.0001 s |
| **Tổng thời gian trung bình / ảnh** | **1.1199 s** |

*(Thời gian khởi tạo nạp model OCR lần đầu: 4.39 s; dữ liệu chi tiết từng ảnh xem tại `test_results.csv`.)*
