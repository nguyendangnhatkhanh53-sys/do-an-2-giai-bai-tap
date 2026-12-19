# Hệ thống Hỗ trợ Giải Bài Tập Tự Động từ Ảnh

> **Đồ án 2 — Môn Thị giác Máy tính** · Khoa Công nghệ Thông tin, Trường ĐH Khoa học Tự nhiên, ĐHQG-HCM

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://do-an-2-giai-bai-tap.streamlit.app)

Ứng dụng web viết bằng **Streamlit** (giao diện **Glassify**) cho phép tải ảnh đề bài hoặc chụp trực tiếp từ webcam, tiền xử lý ảnh bằng **OpenCV** theo thời gian thực và chạy tự động qua chuỗi **3 module** để nhận diện chữ, tách từ khóa và tìm kiếm lời giải.

- **Web Demo Public:** https://do-an-2-giai-bai-tap.streamlit.app
- **Repository:** https://github.com/nguyendangnhatkhanh53-sys/do-an-2-giai-bai-tap

---

## Kiến trúc Pipeline

```text
Ảnh đề bài (Upload / Webcam)
   │
   ▼
[Tiền xử lý tương tác trong app.py]
   • Tự xoay EXIF + Xoay 90° (trái/phải/reset)
   • Kéo cắt đúng 1 câu hỏi (cropper.py)
   • Chỉnh OpenCV thời gian thực (Grayscale → Gaussian Blur → Adaptive / Global / Otsu)
   │
   ▼
01. tool1_ocr.py      → Trích xuất văn bản từ ảnh (PaddleOCR / EasyOCR / Gemini Vision / Tesseract / OCR.space)
   │
   ▼
02. tool2_keywords.py → Chuẩn hóa OCR & tách từ khóa (Gemini API / bộ lọc tiếng Việt cục bộ)
   │
   ▼
03. tool3_search.py   → Tìm kiếm lời giải (Serper / Google CSE / Tavily / link lọc Google, VietJack, Loigiaihay, Hoc247)
```

---

## Tính năng nổi bật

- **Giao diện Glassify hiện đại:** Phong cách kính mờ (frosted glass) trên nền aurora sáng tương phản cao, kết hợp hiệu ứng con trỏ phát sáng & phản quang bề mặt kính (`cursor_fx.py`, `glassify.css`).
- **Xoay ảnh 90° & Cắt vùng câu hỏi:** Xoay ảnh nằm ngang không giảm chất lượng và kéo khung cắt trực tiếp đúng 1 câu trên trang nhiều câu bằng component tương tác `st.components.v2` (`cropper.py`), không cần cài thêm thư viện ngoài.
- **Chỉnh thông số OpenCV trực tiếp & Xem 4 bước trung gian:** Kéo thanh trượt mức khử nhiễu (`Gaussian Blur`) và chọn chế độ ngưỡng (`Adaptive` / `Global` / `Otsu`) để xem ảnh biến đổi theo thời gian thực, kèm `st.expander` minh họa chuỗi **Ảnh gốc → Ảnh xám → Khử nhiễu → Tách nền**.
- **Sửa nhanh chữ OCR & Tìm lại:** Cho phép chỉnh trực tiếp lỗi nhận diện ký tự/công thức trong ô văn bản hoặc từ khóa rồi bấm tìm lại ngay mà không cần chụp lại ảnh.
- **Lịch sử phiên làm việc (Session History):** Lưu tạm tối đa 15 câu vừa giải ở cột bên trái để bấm mở lại nhanh lúc thuyết trình, không cần tài khoản hay cơ sở dữ liệu.

---

## Cấu trúc thư mục

```text
.
├── .streamlit/
│   └── config.toml        # Cấu hình theme sáng mặc định của Streamlit
├── app.py                 # Giao diện chính, OpenCV thời gian thực & điều phối pipeline
├── cropper.py             # Component kéo cắt vùng câu hỏi (st.components.v2)
├── cursor_fx.py           # Hiệu ứng con trỏ phát sáng & ánh sáng phản chiếu
├── glassify.css           # Stylesheet Glassify (frosted glass, responsive)
├── tool1_ocr.py           # Module 1: Nhận diện văn bản (OCR)
├── tool2_keywords.py      # Module 2: Làm sạch chữ & tách từ khóa
├── tool3_search.py        # Module 3: Tìm kiếm lời giải
├── requirements.txt       # Danh sách thư viện Python
├── packages.txt           # Gói hệ thống Linux cho Streamlit Cloud (tesseract-ocr-vie)
├── Open.bat               # Chạy nhanh ứng dụng trên Windows
└── .gitignore             # Loại trừ venv, __pycache__, .env
```

---

## Cài đặt & Chạy trên máy (Local)

**Yêu cầu:** Python `3.10+` và Streamlit `>= 1.51.0` (để hỗ trợ `st.components.v2` và `width="stretch"`).

```bash
# 1. Tạo và kích hoạt môi trường ảo
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # macOS / Linux

# 2. Cài đặt thư viện
pip install -r requirements.txt

# 3. Chạy ứng dụng
streamlit run app.py
```

Trên Windows, sau khi đã tạo `venv` xong có thể nhấp đúp trực tiếp file `Open.bat` để mở nhanh.

---

## Cấu hình API Key (tùy chọn)

Ứng dụng **chạy được ngay không cần API key** (dùng Tesseract offline trên Streamlit Cloud + bộ lọc từ khóa cục bộ + link tìm kiếm trực tiếp). Để tăng độ chính xác nhận diện công thức toán và lấy kết quả Google Search trực tiếp, tạo file `.env` ở máy (hoặc dán vào **Streamlit Cloud → Manage app → Settings → Secrets**):

```toml
# Tùy chọn — dùng Gemini cho cả OCR Vision (tool1_ocr) và tách từ khóa (tool2_keywords)
GEMINI_API_KEY = "your-gemini-api-key"

# Tùy chọn — chọn 1 trong 3 nguồn tìm kiếm tự động cho tool3_search
SERPER_API_KEY = "your-serper-api-key"
# GOOGLE_API_KEY = "..."
# GOOGLE_CSE_ID  = "..."
# TAVILY_API_KEY = "..."
```

> **Lưu ý:** Không bao giờ đẩy file `.env` hoặc `.streamlit/secrets.toml` lên GitHub.

---

## Triển khai trên Streamlit Community Cloud

1. Đẩy các file nguồn lên GitHub (bao gồm `packages.txt` để server tự cài `tesseract-ocr` và `tesseract-ocr-vie`).
2. Vào [share.streamlit.io](https://share.streamlit.io) → **Create app** → chọn repo, nhánh `main`, tệp chính `app.py` → bấm **Deploy**.
3. Khi cập nhật code sau này, chỉ cần commit/upload file mới lên GitHub — Streamlit Cloud sẽ tự động cập nhật lại web.

---

## Thành viên nhóm

| Thành viên | MSSV | Phụ trách |
| :--- | :---: | :--- |
| Nguyễn Đặng Nhật Khánh | 26127210 | Giao diện Web Glassify (`app.py`, `cropper.py`, `cursor_fx.py`), tích hợp Pipeline & Deploy |
| Chúng Gia Thành | 26127423 | Xử lý ảnh OpenCV |
| Hoàng | *(cập nhật)* | Nhận diện chữ OCR (`tool1_ocr.py`) |
| Mai Hải Sơn | 26127395 | Làm sạch & tách từ khóa (`tool2_keywords.py`) |
| Dũng | *(cập nhật)* | Tìm kiếm lời giải (`tool3_search.py`) |
| Lê Xuân Hiếu | 26127124 | Lọc, đánh giá & tổng hợp kết quả |
