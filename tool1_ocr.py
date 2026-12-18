"""
tool1_ocr.py (Hoàng) — Nhận diện văn bản (OCR) từ ảnh sau tiền xử lý OpenCV.

Quy ước với app.py:
    run(processed_img: np.ndarray) -> str

Thứ tự engine OCR tự động (ưu tiên local trước, rồi nhẹ RAM cho Cloud):
1. PaddleOCR (nếu đã cài `paddleocr` — cấu hình tiếng Việt của nhóm, lazy-load)
2. EasyOCR (nếu đã cài `easyocr`, lazy-load)
3. Gemini Vision API (nếu có `GEMINI_API_KEY` trong .env / Streamlit Secrets)
4. OCR.space API miễn phí (fallback qua `requests`, hỗ trợ tiếng Việt `vnm`,
   không cần cài thêm thư viện và không tốn RAM trên Streamlit Cloud)
"""

from __future__ import annotations

import io
import os
from typing import Any

import numpy as np
import requests
from PIL import Image

try:
    import cv2
except ImportError:
    cv2 = None

_paddle_engine: Any = None
_easyocr_reader: Any = None


def _to_uint8_array(img: np.ndarray) -> np.ndarray:
    arr = np.asarray(img)
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return arr


def _to_bgr(img: np.ndarray) -> np.ndarray:
    arr = _to_uint8_array(img)
    if arr.ndim == 2:
        if cv2 is not None:
            return cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
        return np.stack([arr, arr, arr], axis=-1)
    if arr.ndim == 3 and arr.shape[2] == 4:
        return arr[:, :, :3]
    return arr


def _to_pil_rgb(img: np.ndarray) -> Image.Image:
    arr = _to_uint8_array(img)
    if arr.ndim == 2:
        return Image.fromarray(arr, mode="L").convert("RGB")
    if arr.ndim == 3 and arr.shape[2] >= 3:
        # Ảnh OpenCV ở dạng BGR -> đảo sang RGB cho PIL
        return Image.fromarray(arr[:, :, :3][:, :, ::-1], mode="RGB")
    return Image.fromarray(arr).convert("RGB")


def _encode_image_bytes(img: np.ndarray, *, max_side: int = 1600, max_kb: int = 900) -> tuple[bytes, str]:
    """Encode image compactly so APIs (especially OCR.space 1MB limit) succeed reliably."""
    pil = _to_pil_rgb(img)
    pil.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)

    buf = io.BytesIO()
    pil.save(buf, format="PNG", optimize=True)
    png_bytes = buf.getvalue()
    if len(png_bytes) <= max_kb * 1024:
        return png_bytes, "image/png"

    for quality in (88, 76, 65):
        buf = io.BytesIO()
        pil.save(buf, format="JPEG", quality=quality, optimize=True)
        jpg_bytes = buf.getvalue()
        if len(jpg_bytes) <= max_kb * 1024:
            return jpg_bytes, "image/jpeg"
    return jpg_bytes, "image/jpeg"


def _run_paddleocr(img: np.ndarray) -> str | None:
    global _paddle_engine
    try:
        from paddleocr import PaddleOCR
    except ImportError:
        return None

    if _paddle_engine is None:
        try:
            _paddle_engine = PaddleOCR(
                lang="vi",
                use_doc_orientation_classify=False,
                use_doc_unwarping=False,
                use_textline_orientation=False,
                enable_mkldnn=False,
            )
        except TypeError:
            _paddle_engine = PaddleOCR(lang="vi", show_log=False)

    bgr = _to_bgr(img)
    lines: list[str] = []
    if hasattr(_paddle_engine, "predict"):
        res = _paddle_engine.predict(bgr)
        for item in res or []:
            if isinstance(item, dict) and item.get("rec_texts"):
                lines.extend(str(t).strip() for t in item["rec_texts"] if str(t).strip())
    else:
        res = _paddle_engine.ocr(bgr, cls=False)
        for page in res or []:
            for det in page or []:
                if det and len(det) >= 2 and det[1]:
                    txt = str(det[1][0]).strip()
                    if txt:
                        lines.append(txt)
    return "\n".join(lines).strip()


def _run_easyocr(img: np.ndarray) -> str | None:
    global _easyocr_reader
    try:
        import easyocr
    except ImportError:
        return None

    if _easyocr_reader is None:
        _easyocr_reader = easyocr.Reader(["vi", "en"], gpu=False)
    lines = _easyocr_reader.readtext(_to_bgr(img), detail=0, paragraph=True)
    return "\n".join(str(line).strip() for line in lines if str(line).strip()).strip()


def _run_gemini_ocr(img: np.ndarray, api_key: str) -> str | None:
    try:
        from google import genai
        from google.genai import types
    except ImportError:
        return None

    img_bytes, mime = _encode_image_bytes(img, max_side=2048, max_kb=3000)
    model_name = os.getenv("GEMINI_OCR_MODEL", "gemini-2.5-flash").strip() or "gemini-2.5-flash"
    client = genai.Client(api_key=api_key)
    prompt = (
        "Hãy trích xuất CHÍNH XÁC toàn bộ nội dung chữ tiếng Việt và công thức toán/lý/hóa "
        "trong ảnh đề bài này. Chỉ trả về nguyên văn nội dung đề bài, không giải bài, "
        "không thêm lời bình luận hay markdown."
    )
    response = client.models.generate_content(
        model=model_name,
        contents=[
            types.Part.from_text(text=prompt),
            types.Part.from_bytes(data=img_bytes, mime_type=mime),
        ],
    )
    return (response.text or "").strip()


def _run_ocr_space(img: np.ndarray) -> str | None:
    # shortcut: dùng public demo key của OCR.space khi chưa cài PaddleOCR/EasyOCR và chưa đặt GEMINI_API_KEY; thêm GEMINI_API_KEY hoặc OCR_SPACE_API_KEY vào .env/Secrets để ổn định và không bị giới hạn lượt dùng chung
    api_key = os.getenv("OCR_SPACE_API_KEY", "").strip() or "helloworld"
    img_bytes, mime = _encode_image_bytes(img, max_side=1600, max_kb=900)
    ext = "png" if mime == "image/png" else "jpg"

    resp = requests.post(
        "https://api.ocr.space/parse/image",
        headers={"apikey": api_key},
        files={"file": (f"question.{ext}", img_bytes, mime)},
        data={
            "language": "vnm",
            "isOverlayRequired": "false",
            "scale": "true",
            "OCREngine": "1",
        },
        timeout=20,
    )
    resp.raise_for_status()
    payload = resp.json()
    if payload.get("IsErroredOnProcessing"):
        return None

    parsed = payload.get("ParsedResults") or []
    texts = [str(item.get("ParsedText") or "").strip() for item in parsed]
    return "\n".join(t for t in texts if t).strip()


def run(processed_img: np.ndarray) -> str:
    """Nhận diện văn bản từ ảnh đầu ra của preprocess.py."""
    if processed_img is None or getattr(processed_img, "size", 0) == 0:
        return ""

    # 1. PaddleOCR (local, ưu tiên nếu máy đã cài)
    try:
        text = _run_paddleocr(processed_img)
        if text:
            return text
    except Exception:
        pass

    # 2. EasyOCR (local, nếu máy đã cài)
    try:
        text = _run_easyocr(processed_img)
        if text:
            return text
    except Exception:
        pass

    # 3. Gemini Vision OCR (nếu có GEMINI_API_KEY trong .env hoặc Streamlit Secrets)
    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    if gemini_key:
        try:
            text = _run_gemini_ocr(processed_img, gemini_key)
            if text:
                return text
        except Exception:
            pass

    # 4. OCR.space API miễn phí (không cần cài thêm gói, chạy mượt trên Cloud free)
    try:
        text = _run_ocr_space(processed_img)
        if text:
            return text
    except Exception:
        pass

    return (
        "[Không thể nhận diện văn bản từ ảnh — vui lòng kiểm tra kết nối mạng, "
        "cắt sát vùng chữ rõ nét hơn hoặc thêm GEMINI_API_KEY vào .env / Secrets]"
    )
