"""
tool2_keywords.py (Sơn) — Làm sạch văn bản OCR & tách từ khóa tìm kiếm lời giải.

Quy ước với app.py:
    run(raw_text: str) -> str

Thứ tự xử lý tự động:
1. Gemini API (`google-genai`) nếu có `GEMINI_API_KEY` trong .env / Streamlit Secrets
   -> hiểu ngữ cảnh đề bài tiếng Việt, sửa lỗi OCR nhẹ và rút gọn thành 1 truy vấn chuẩn.
2. Bộ làm sạch & tách từ khóa cục bộ (fallback không cần API key):
   -> loại tiền tố số câu (Câu 26:, Bài 1.), lược bớt dãy đáp án trắc nghiệm A/B/C/D,
   giữ nguyên biểu thức toán/lý/hóa và cắt gọn tối ưu cho công cụ tìm kiếm.
"""

from __future__ import annotations

import os
import re

_PREFIX_RE = re.compile(
    r"^(?:(?:phần|phan|chương|chuong|đề|de|mục|muc)\s+[ivx\d]+\s*[:.)\-]?\s*)*"
    r"(?:câu|cau|bài|bai|bài\s+tập|bai\s+tap|question|ex)\s*\d+\s*[:.)\-]?\s*",
    flags=re.IGNORECASE,
)

# Cắt phần đáp án trắc nghiệm phía sau (A. ... B. ... C. ... D. ...) nếu câu dẫn đã rõ
_MCQ_SPLIT_RE = re.compile(r"(?:\s+|^)[Aa]\s*[.)]\s+.*?\s+[Bb]\s*[.)]\s+", flags=re.DOTALL)

_NOISE_CHARS_RE = re.compile(r"[|_~`•▪►◆◇★☆]+")


def _clean_ocr_text(raw_text: str) -> str:
    text = _NOISE_CHARS_RE.sub(" ", raw_text or "")
    text = " ".join(text.split()).strip()
    if not text or text.startswith("[Không thể nhận diện"):
        return ""
    return text


def _extract_with_gemini(cleaned_text: str, api_key: str) -> str | None:
    try:
        from google import genai
    except ImportError:
        return None

    model_name = (
        os.getenv("GEMINI_KEYWORD_MODEL", "gemini-2.5-flash").strip()
        or "gemini-2.5-flash"
    )
    client = genai.Client(api_key=api_key)
    prompt = (
        "Bạn là công cụ tách từ khóa tìm kiếm lời giải bài tập học sinh Việt Nam.\n"
        "Từ văn bản OCR sau, hãy:\n"
        "1) Sửa nhẹ lỗi chính tả rõ ràng do OCR (nếu có).\n"
        "2) Bỏ số thứ tự câu (như 'Câu 1:') và các lựa chọn trắc nghiệm A/B/C/D.\n"
        "3) Giữ nguyên công thức toán/lý/hóa, số liệu và tên tác phẩm/nhân vật.\n"
        "4) Trả về DUY NHẤT 1 dòng câu truy vấn Google ngắn gọn (tối đa 25 từ), "
        "không giải bài, không thêm ngoặc kép hay markdown.\n\n"
        f"Văn bản OCR:\n{cleaned_text}"
    )
    response = client.models.generate_content(model=model_name, contents=prompt)
    out = " ".join((response.text or "").split()).strip(" \"'`")
    return out or None


def _extract_locally(cleaned_text: str, max_len: int = 140) -> str:
    text = _PREFIX_RE.sub("", cleaned_text).strip()
    if not text:
        text = cleaned_text

    # Nếu là câu trắc nghiệm và phần câu hỏi phía trước đủ dài (>= 18 ký tự), bỏ A/B/C/D để search chuẩn hơn
    mcq_match = _MCQ_SPLIT_RE.search(text)
    if mcq_match and mcq_match.start() >= 18:
        text = text[: mcq_match.start()].strip(" :;,-")

    if len(text) <= max_len:
        return text

    # Cắt gọn tại ranh giới từ
    cut = text[:max_len].rsplit(" ", 1)[0].strip(" ,;:-")
    return cut or text[:max_len]


def run(raw_text: str) -> str:
    """Làm sạch văn bản OCR thô và trả về chuỗi từ khóa tìm kiếm tối ưu."""
    cleaned = _clean_ocr_text(raw_text)
    if not cleaned:
        return ""

    # 1. Gemini API (ưu tiên nếu có GEMINI_API_KEY trong .env / Secrets)
    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    if gemini_key:
        try:
            query = _extract_with_gemini(cleaned, gemini_key)
            if query:
                return query
        except Exception:
            pass

    # 2. Fallback tách từ khóa tiếng Việt cục bộ (không cần API key)
    # shortcut: chưa có GEMINI_API_KEY thì lọc rule-based tiếng Việt; thêm GEMINI_API_KEY vào .env/Secrets để Gemini tự sửa lỗi OCR & rút gọn theo ngữ cảnh
    return _extract_locally(cleaned)
