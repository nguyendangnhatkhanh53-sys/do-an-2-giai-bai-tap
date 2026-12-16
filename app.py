"""
app.py — Giao diện Web (Streamlit) & Tích hợp Pipeline Đồ án Thị giác Máy tính
Chạy lệnh: streamlit run app.py

Quy ước hàm đầu vào / đầu ra cho các thành viên trong nhóm:
1. preprocess.py     (Thành):  run(image_bgr: np.ndarray) -> np.ndarray
2. tool1_ocr.py      (Hoàng):  run(processed_img: np.ndarray) -> str
3. tool2_keywords.py (Sơn):    run(raw_text: str) -> str
4. tool3_search.py   (Dũng):   run(query: str) -> list[dict]
   # Mỗi dict gồm: {"title": str, "link": str, "snippet": str}
5. postprocess.py    (Hiếu):   run(results: list[dict], raw_text: str) -> list[dict]
   # Trả về danh sách đã lọc/xếp hạng cùng định dạng, có thể kèm thêm "summary": str
"""

from __future__ import annotations

import hashlib
import html
import importlib
import io
import os
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import numpy as np
import streamlit as st
from dotenv import load_dotenv
from PIL import Image, ImageOps

from cropper import render_image_cropper
from cursor_fx import mount_cursor_fx

try:
    import cv2
except ImportError:
    cv2 = None

load_dotenv()

# Đồng bộ Streamlit Cloud Secrets sang biến môi trường cho các module của nhóm
try:
    for _secret_key, _secret_val in st.secrets.items():
        if isinstance(_secret_val, str) and _secret_key not in os.environ:
            os.environ[_secret_key] = _secret_val
except Exception:
    pass

# ---------------------------------------------------------------------------
# 1. Tự động nạp các module của nhóm (nếu có trong cùng thư mục)
# ---------------------------------------------------------------------------
MODULE_SPECS = [
    ("preprocess", "Thành — Tiền xử lý OpenCV"),
    ("tool1_ocr", "Hoàng — Nhận diện OCR"),
    ("tool2_keywords", "Sơn — Tách từ khóa (Gemini)"),
    ("tool3_search", "Dũng — Tìm kiếm lời giải"),
    ("postprocess", "Hiếu — Lọc & tổng hợp kết quả"),
]


def load_team_modules() -> dict[str, Any]:
    loaded = {}
    for mod_name, _ in MODULE_SPECS:
        try:
            mod = importlib.import_module(mod_name)
            if hasattr(mod, "run") and callable(mod.run):
                loaded[mod_name] = mod
            else:
                loaded[mod_name] = None
        except Exception:
            loaded[mod_name] = None
    return loaded


# ---------------------------------------------------------------------------
# 2. Hàm giả lập (Mock) để chạy thử giao diện ngay khi nhóm chưa ghép đủ code
# ---------------------------------------------------------------------------
def compute_opencv_stages(
    image_bgr: np.ndarray,
    *,
    blur_ksize: int = 3,
    mode: str = "Adaptive",
    block_size: int = 21,
    c_offset: int = 10,
    thresh_val: int = 140,
) -> tuple[dict[str, np.ndarray], int | None]:
    """Return intermediate OpenCV stages (gray, blur, thresh) safely."""
    if cv2 is None:
        return {"gray": image_bgr, "blur": image_bgr, "thresh": image_bgr}, None

    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    k = max(1, int(blur_ksize))
    if k > 1:
        if k % 2 == 0:
            k += 1
        denoised = cv2.GaussianBlur(gray, (k, k), 0)
    else:
        denoised = gray

    if mode == "Global":
        t = max(0, min(255, int(thresh_val)))
        _, thresh = cv2.threshold(denoised, t, 255, cv2.THRESH_BINARY)
        return {"gray": gray, "blur": denoised, "thresh": thresh}, t

    if mode == "Otsu":
        otsu_t, thresh = cv2.threshold(
            denoised, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )
        return {"gray": gray, "blur": denoised, "thresh": thresh}, int(round(otsu_t))

    bs = max(3, int(block_size))
    if bs % 2 == 0:
        bs += 1
    thresh = cv2.adaptiveThreshold(
        denoised,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        bs,
        int(c_offset),
    )
    return {"gray": gray, "blur": denoised, "thresh": thresh}, None


def apply_opencv_preprocess(
    image_bgr: np.ndarray,
    *,
    blur_ksize: int = 3,
    mode: str = "Adaptive",
    block_size: int = 21,
    c_offset: int = 10,
    thresh_val: int = 140,
) -> tuple[np.ndarray, int | None]:
    """Apply grayscale + optional Gaussian blur + thresholding safely."""
    stages, computed_t = compute_opencv_stages(
        image_bgr,
        blur_ksize=blur_ksize,
        mode=mode,
        block_size=block_size,
        c_offset=c_offset,
        thresh_val=thresh_val,
    )
    return stages["thresh"], computed_t


def mock_preprocess(image_bgr: np.ndarray) -> np.ndarray:
    return apply_opencv_preprocess(image_bgr)[0]


def mock_ocr(_processed_img: np.ndarray) -> str:
    return (
        "Câu 1: Giải phương trình bậc hai x^2 - 5x + 6 = 0 "
        "và tính tổng bình phương hai nghiệm."
    )


def mock_keywords(raw_text: str) -> str:
    cleaned = " ".join(raw_text.split())
    stripped = re.sub(r"^(?:câu|bài)\s*\d+\s*[:.)\-]?\s*", "", cleaned, flags=re.IGNORECASE)
    return stripped[:180] if stripped else cleaned[:180]


def mock_search(query: str) -> list[dict[str, str]]:
    return [
        {
            "title": f"Lời giải chi tiết: {query} - VietJack",
            "link": "https://vietjack.com/",
            "snippet": "Ta có Δ = (-5)^2 - 4.1.6 = 1 > 0. Phương trình có hai nghiệm phân biệt x1 = 2, x2 = 3...",
        },
        {
            "title": f"Hướng dẫn giải nhanh: {query} - Loigiaihay",
            "link": "https://loigiaihay.com/",
            "snippet": "Áp dụng hệ thức Vi-ét: x1 + x2 = 5, x1.x2 = 6. Suy ra x1^2 + x2^2 = (x1 + x2)^2 - 2x1x2 = 13.",
        },
        {
            "title": "Bài tập tương tự phương trình bậc hai - Hoc247",
            "link": "https://hoc247.net/",
            "snippet": "Tổng hợp các dạng toán ứng dụng định lý Vi-ét tính giá trị biểu thức đối xứng...",
        },
    ]


def mock_postprocess(results: list[dict[str, str]], _raw_text: str) -> list[dict[str, str]]:
    seen_links = set()
    cleaned = []
    for item in results:
        link = item.get("link", "")
        if link and link not in seen_links:
            seen_links.add(link)
            cleaned.append(item)
    return cleaned


# ---------------------------------------------------------------------------
# 3. Cấu hình & Giao diện Glassify (Streamlit)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Giải Bài Tập Tự Động — CV Project",
    page_icon=":material/auto_stories:",
    layout="wide",
)

css_path = Path(__file__).with_name("glassify.css")
if css_path.exists():
    st.html(css_path)
mount_cursor_fx()

PIPELINE_STEPS = [
    ("01", "OpenCV", "preprocess"),
    ("02", "OCR", "tool1_ocr"),
    ("03", "Keywords", "tool2_keywords"),
    ("04", "Search", "tool3_search"),
    ("05", "Post-process", "postprocess"),
]
MAX_HISTORY = 15

st.session_state.setdefault("history", [])
st.session_state.setdefault("history_seq", 0)
st.session_state.setdefault("selected_history_id", None)
st.session_state.setdefault("img_rotations", {})


def rotate_clockwise(image: Image.Image, degrees: int) -> Image.Image:
    """Lossless 90-degree clockwise rotation via PIL transpose."""
    angle = int(degrees) % 360
    if angle == 90:
        return image.transpose(Image.Transpose.ROTATE_270)
    if angle == 180:
        return image.transpose(Image.Transpose.ROTATE_180)
    if angle == 270:
        return image.transpose(Image.Transpose.ROTATE_90)
    return image


def _rotate_image(image_id: str, delta: int) -> None:
    rotations = st.session_state["img_rotations"]
    rotations[image_id] = (rotations.get(image_id, 0) + delta) % 360


def _reset_rotation(image_id: str) -> None:
    st.session_state["img_rotations"][image_id] = 0


def make_history_label(query: str, raw_text: str, max_len: int = 34) -> str:
    text = " ".join((query or raw_text or "").split())
    if not text:
        return "Bài tập chưa có nội dung"
    return text if len(text) <= max_len else text[: max_len - 1].rstrip() + "…"


def _select_history(entry_id: int) -> None:
    st.session_state["selected_history_id"] = entry_id


def _clear_history() -> None:
    st.session_state["history"] = []
    st.session_state["selected_history_id"] = None


def push_history(entry: dict[str, Any]) -> None:
    history = st.session_state["history"]
    history.insert(0, entry)
    if len(history) > MAX_HISTORY:
        del history[MAX_HISTORY:]
    st.session_state["selected_history_id"] = entry["id"]


def get_selected_history() -> dict[str, Any] | None:
    target_id = st.session_state.get("selected_history_id")
    for item in st.session_state["history"]:
        if item["id"] == target_id:
            return item
    return None


def rerun_search_for_entry(
    entry: dict[str, Any],
    *,
    raw_text: str,
    query_override: str | None = None,
) -> None:
    """Re-run keywords/search/postprocess after user edits OCR or keyword text."""
    timings = dict(entry["timings"])
    with st.status("Đang tìm lại lời giải theo nội dung đã sửa...", expanded=True) as status:
        if query_override is None:
            st.write("1/3 Đang làm sạch đề & tách từ khóa (`tool2_keywords.py`)...")
            t0 = time.perf_counter()
            query = get_runner("tool2_keywords", mock_keywords)(raw_text)
            timings["Keywords"] = time.perf_counter() - t0
            step_offset = 1
            total_steps = 3
        else:
            query = query_override
            step_offset = 0
            total_steps = 2

        st.write(f"{step_offset + 1}/{total_steps} Đang tìm kiếm lời giải (`tool3_search.py`)...")
        t0 = time.perf_counter()
        raw_results = get_runner("tool3_search", mock_search)(query)
        timings["Search"] = time.perf_counter() - t0

        st.write(f"{step_offset + 2}/{total_steps} Đang lọc & xếp hạng kết quả (`postprocess.py`)...")
        t0 = time.perf_counter()
        final_results = get_runner("postprocess", mock_postprocess)(raw_results, raw_text)
        timings["Post-process"] = time.perf_counter() - t0

        total_time = sum(timings.values())
        status.update(
            label=f"Đã cập nhật kết quả mới ({total_time:.2f} giây)!",
            state="complete",
            expanded=False,
        )

    entry["raw_text"] = str(raw_text)
    entry["query"] = str(query)
    entry["results"] = list(final_results)
    entry["timings"] = timings
    entry["total_time"] = total_time
    entry["label"] = make_history_label(entry["query"], entry["raw_text"])
    entry["timestamp"] = datetime.now().strftime("%H:%M:%S")
    entry["rev"] = entry.get("rev", 0) + 1
    st.rerun()


def render_pipeline_results(entry: dict[str, Any], *, from_history: bool = False) -> None:
    if from_history:
        st.html(
            f"""
            <div class="glass-history-banner">
                <span>Đang xem lại từ lịch sử phiên: {html.escape(entry["label"])}</span>
                <span class="glass-history-banner-time">{html.escape(entry["timestamp"])}</span>
            </div>
            """
        )

    orig_img = entry["orig_image"]
    is_cropped = entry["is_cropped"]

    render_section_header(
        "01",
        "So sánh ảnh gốc và ảnh sau tiền xử lý OpenCV",
        "Đối chiếu trực quan ảnh đầu vào và đầu ra từ preprocess.py",
    )
    col1, col2 = st.columns(2, gap="medium")
    with col1:
        with st.container(border=True):
            orig_caption = (
                f"Ảnh vùng câu hỏi đã cắt ({orig_img.width} × {orig_img.height} px)"
                if is_cropped
                else "Ảnh gốc"
            )
            st.image(orig_img, caption=orig_caption, width="stretch")
    with col2:
        with st.container(border=True):
            st.image(
                entry["proc_image"],
                caption="Ảnh sau tiền xử lý (preprocess.py)",
                width="stretch",
            )

    with st.expander(
        "Xem từng bước xử lý OpenCV: Ảnh gốc → Ảnh xám (Grayscale) → Khử nhiễu (Blur) → Tách nền (Threshold)",
        icon=":material/layers:",
        expanded=False,
    ):
        cv_params = entry.get("cv_params") or {}
        orig_bgr = np.array(orig_img)[:, :, ::-1].copy()
        stages, stage_t = compute_opencv_stages(orig_bgr, **cv_params)
        k = int(cv_params.get("blur_ksize", 3))
        mode = str(cv_params.get("mode", "Adaptive"))
        blur_caption = "3. Khử nhiễu (Tắt)" if k <= 1 else f"3. Khử nhiễu (Blur {k}×{k})"
        if mode == "Global":
            thresh_caption = f"4. Tách nền (Global T={stage_t})"
        elif mode == "Otsu":
            thresh_caption = f"4. Tách nền (Otsu T={stage_t})"
        else:
            thresh_caption = f"4. Tách nền ({mode})"

        s1, s2, s3, s4 = st.columns(4, gap="small")
        with s1:
            st.image(orig_img, caption="1. Ảnh gốc", width="stretch")
        with s2:
            st.image(stages["gray"], caption="2. Ảnh xám (Grayscale)", width="stretch")
        with s3:
            st.image(stages["blur"], caption=blur_caption, width="stretch")
        with s4:
            st.image(entry["proc_image"], caption=thresh_caption, width="stretch")

    render_section_header(
        "02",
        "Kết quả nhận diện chữ & Từ khóa tìm kiếm",
        "Có thể sửa trực tiếp chữ OCR hoặc công thức bị nhận nhầm rồi bấm Tìm lại ngay mà không cần chụp lại ảnh",
    )
    c_ocr, c_kw = st.columns(2, gap="medium")
    entry_id = entry["id"]
    rev = entry.get("rev", 0)
    with c_ocr:
        with st.container(border=True):
            edited_raw = st.text_area(
                "Văn bản OCR thô (`tool1_ocr.py`)",
                value=str(entry["raw_text"]),
                height=120,
                key=f"ocr_text_{entry_id}_v{rev}",
            )
            rerun_ocr_btn = st.button(
                "Tách từ khóa & Tìm lại",
                icon=":material/manage_search:",
                key=f"rerun_ocr_{entry_id}_v{rev}",
                width="stretch",
            )
    with c_kw:
        with st.container(border=True):
            edited_kw = st.text_area(
                "Từ khóa tìm kiếm (`tool2_keywords.py`)",
                value=str(entry["query"]),
                height=120,
                key=f"kw_text_{entry_id}_v{rev}",
            )
            rerun_kw_btn = st.button(
                "Tìm lại theo từ khóa này",
                icon=":material/search:",
                key=f"rerun_kw_{entry_id}_v{rev}",
                width="stretch",
            )

    if rerun_ocr_btn:
        if not edited_raw.strip():
            st.warning("Vui lòng nhập nội dung đề bài trước khi tìm lại.")
        else:
            rerun_search_for_entry(entry, raw_text=edited_raw.strip())

    if rerun_kw_btn:
        if not edited_kw.strip():
            st.warning("Vui lòng nhập từ khóa tìm kiếm trước khi tìm lại.")
        else:
            rerun_search_for_entry(
                entry,
                raw_text=edited_raw.strip() or entry["raw_text"],
                query_override=edited_kw.strip(),
            )

    final_results = entry["results"]
    render_section_header(
        "03",
        "Gợi ý lời giải tìm được",
        f"Tìm thấy {len(final_results)} nguồn tham khảo phù hợp"
        if final_results
        else "Chưa tìm thấy nguồn phù hợp",
    )
    if not final_results:
        st.warning("Không tìm thấy lời giải phù hợp cho đề bài này.")
    else:
        render_result_cards(final_results)

    timings = entry["timings"]
    render_section_header(
        "04",
        "Thời gian xử lý từng bước",
        f"Tổng thời gian chạy toàn bộ pipeline: {entry['total_time']:.2f} giây",
    )
    metric_tiles = "".join(
        f"""
        <div class="glass-metric-tile">
            <div class="glass-metric-label">{html.escape(step_name)}</div>
            <div class="glass-metric-value">{secs:.2f}s</div>
        </div>
        """
        for step_name, secs in timings.items()
    )
    st.html(f'<div class="glass-metrics-grid">{metric_tiles}</div>')


def safe_http_url(url: str) -> str:
    parsed = urlparse(url.strip())
    return url.strip() if parsed.scheme in ("http", "https") and parsed.netloc else ""


def extract_domain(url: str) -> str:
    host = urlparse(url).netloc.lower()
    return host[4:] if host.startswith("www.") else host


def render_section_header(num: str, title: str, subtitle: str = "") -> None:
    sub_html = f'<p class="glass-section-sub">{html.escape(subtitle)}</p>' if subtitle else ""
    st.html(
        f"""
        <div class="glass-section-header">
            <div class="glass-section-badge">{html.escape(num)}</div>
            <div>
                <h3 class="glass-section-title">{html.escape(title)}</h3>
                {sub_html}
            </div>
        </div>
        """
    )


def render_result_cards(results: list[dict[str, str]]) -> None:
    cards: list[str] = []
    ext_icon = '<span class="glass-icon glass-icon--external" aria-hidden="true"></span>'
    spark_icon = '<span class="glass-icon glass-icon--bulb" aria-hidden="true"></span>'

    for idx, item in enumerate(results, start=1):
        title = html.escape(str(item.get("title") or f"Kết quả #{idx}"))
        link = safe_http_url(str(item.get("link") or ""))
        snippet = html.escape(str(item.get("snippet") or ""))
        summary = html.escape(str(item.get("summary") or ""))

        domain = html.escape(extract_domain(link)) if link else ""
        domain_html = f'<span class="glass-result-domain">{domain}</span>' if domain else ""

        if link:
            safe_href = html.escape(link, quote=True)
            title_html = (
                f'<a class="glass-result-link" href="{safe_href}" '
                f'target="_blank" rel="noopener noreferrer">{title} {ext_icon}</a>'
            )
        else:
            title_html = title

        snippet_html = f'<p class="glass-result-snippet">{snippet}</p>' if snippet else ""
        summary_html = (
            f'<div class="glass-result-summary">{spark_icon}'
            f'<div><strong>Tóm tắt hướng giải:</strong> {summary}</div></div>'
            if summary
            else ""
        )

        cards.append(
            f"""
            <article class="glass-result-card">
                <div class="glass-result-meta">
                    <span class="glass-result-index">#{idx:02d}</span>
                    {domain_html}
                </div>
                <h4 class="glass-result-title">{title_html}</h4>
                {snippet_html}
                {summary_html}
            </article>
            """
        )

    st.html(f'<div class="glass-results-grid">{"".join(cards)}</div>')


modules = load_team_modules()
ready_count = sum(1 for v in modules.values() if v is not None)

with st.sidebar:
    st.html(
        """
        <div class="glass-sidebar-brand">
            <div class="glass-sidebar-logo">
                <span class="glass-icon glass-icon--eye" aria-hidden="true"></span>
            </div>
            <div>
                <div class="glass-sidebar-brand-title">CV Pipeline Studio</div>
                <div class="glass-sidebar-brand-sub">Đồ án Thị giác Máy tính</div>
            </div>
        </div>
        """
    )

    force_mock = st.toggle(
        "Bật chế độ giả lập (Mock Mode)",
        value=not all(modules.values()),
        help="Dùng dữ liệu mẫu cho những module chưa có file .py thật.",
    )

    st.html('<div class="glass-sidebar-label">Trạng thái các Module</div>')
    mod_cards: list[str] = []
    for mod_name, label in MODULE_SPECS:
        is_ready = modules.get(mod_name) is not None
        if is_ready and not force_mock:
            pill_cls, pill_text = "glass-pill--live", "Live"
        elif is_ready and force_mock:
            pill_cls, pill_text = "glass-pill--mock", "Mock"
        else:
            pill_cls, pill_text = "glass-pill--wait", "Chưa có file"

        mod_cards.append(
            f"""
            <div class="glass-module-card">
                <div class="glass-module-top">
                    <span class="glass-module-file">{html.escape(mod_name)}.py</span>
                    <span class="glass-pill {pill_cls}">
                        <span class="glass-pill-dot"></span>{pill_text}
                    </span>
                </div>
                <div class="glass-module-desc">{html.escape(label)}</div>
            </div>
            """
        )
    st.html(f'<div class="glass-module-list">{"".join(mod_cards)}</div>')

    st.html(
        """
        <div class="glass-sidebar-note">
            Đặt các file <code>.py</code> của thành viên cùng thư mục với <code>app.py</code>
            và lưu API key vào file <code>.env</code>.
        </div>
        """
    )

# Hero Glass Banner + Pipeline Flow
arrow_svg = (
    '<span class="glass-step-arrow" aria-hidden="true">'
    '<span class="glass-icon glass-icon--chevron"></span></span>'
)
step_chips: list[str] = []
for idx, (num, title, mod_name) in enumerate(PIPELINE_STEPS):
    is_live = (not force_mock) and (modules.get(mod_name) is not None)
    dot_color = "#10B981" if is_live else "#3B82F6"
    step_chips.append(
        f'<span class="glass-step-chip">'
        f'<span class="glass-step-num">{num}</span>'
        f'{html.escape(title)}'
        f'<span class="glass-pill-dot" style="background:{dot_color};"></span>'
        f"</span>"
    )
    if idx < len(PIPELINE_STEPS) - 1:
        step_chips.append(arrow_svg)

mode_label = (
    f"Mock Mode ({ready_count}/{len(MODULE_SPECS)} module sẵn sàng)"
    if force_mock
    else f"Live Pipeline ({ready_count}/{len(MODULE_SPECS)} module sẵn sàng)"
)
mode_dot = "#3B82F6" if force_mock else "#10B981"

st.html(
    f"""
    <section class="glass-hero">
        <div class="glass-hero-top">
            <span class="glass-eyebrow">Computer Vision Pipeline</span>
            <span class="glass-mode-badge">
                <span class="glass-pill-dot" style="background:{mode_dot};"></span>
                {html.escape(mode_label)}
            </span>
        </div>
        <h1 class="glass-hero-title">Hệ thống Hỗ trợ Giải Bài Tập từ Ảnh</h1>
        <p class="glass-hero-subtitle">
            Tải ảnh chụp đề bài hoặc chụp trực tiếp bằng webcam để chạy tự động qua 5 bước:
            tiền xử lý ảnh, nhận diện chữ, tách từ khóa, tìm kiếm và tổng hợp lời giải.
        </p>
        <div class="glass-pipeline-flow">{"".join(step_chips)}</div>
    </section>
    """
)

tab_upload, tab_camera = st.tabs(
    [":material/upload_file: Tải ảnh lên", ":material/photo_camera: Chụp từ Camera"]
)
uploaded_file = None

with tab_upload:
    file_from_disk = st.file_uploader(
        "Chọn ảnh đề bài",
        type=["png", "jpg", "jpeg", "webp"],
        label_visibility="collapsed",
    )
    if file_from_disk is not None:
        uploaded_file = file_from_disk

with tab_camera:
    file_from_cam = st.camera_input("Chụp ảnh đề bài")
    if file_from_cam is not None:
        uploaded_file = file_from_cam

def get_runner(mod_name: str, fallback_fn):
    if not force_mock and modules.get(mod_name) is not None:
        return modules[mod_name].run
    return fallback_fn


just_ran = False

if uploaded_file is None:
    if get_selected_history() is None:
        st.html(
            """
            <div class="glass-empty-state">
                <div class="glass-empty-icon">
                    <span class="glass-icon glass-icon--upload" aria-hidden="true"></span>
                </div>
                <div>
                    <div class="glass-empty-title">Sẵn sàng nhận ảnh đề bài</div>
                    <div class="glass-empty-desc">
                        Kéo thả ảnh vào khung phía trên hoặc chuyển sang tab Chụp từ Camera để bắt đầu chạy pipeline.
                    </div>
                </div>
            </div>
            """
        )
else:
    # Đọc ảnh đầu vào, xoay hướng đúng & cắt vùng câu hỏi (Crop ảnh)
    raw_bytes = uploaded_file.getvalue()
    image_id = hashlib.md5(raw_bytes).hexdigest()[:12]
    pil_image = ImageOps.exif_transpose(Image.open(io.BytesIO(raw_bytes))).convert("RGB")
    rotation = st.session_state["img_rotations"].get(image_id, 0)
    rotated_image = rotate_clockwise(pil_image, rotation)

    render_section_header(
        "00",
        "Xoay hướng & Cắt vùng câu hỏi (tùy chọn)",
        "Xoay ảnh 90° nếu ảnh chụp bị nằm ngang, rồi kéo chọn đúng 1 câu muốn giải",
    )

    r_col1, r_col2, r_col3, r_col4 = st.columns([1, 1, 1, 1.4], gap="small")
    with r_col1:
        st.button(
            "Xoay trái 90°",
            icon=":material/rotate_left:",
            key=f"rot_left_{image_id}",
            width="stretch",
            on_click=_rotate_image,
            args=(image_id, -90),
        )
    with r_col2:
        st.button(
            "Xoay phải 90°",
            icon=":material/rotate_right:",
            key=f"rot_right_{image_id}",
            width="stretch",
            on_click=_rotate_image,
            args=(image_id, 90),
        )
    with r_col3:
        st.button(
            "Góc gốc (0°)",
            icon=":material/restart_alt:",
            key=f"rot_reset_{image_id}",
            width="stretch",
            disabled=(rotation == 0),
            on_click=_reset_rotation,
            args=(image_id,),
        )
    with r_col4:
        st.html(
            f'<div class="glass-rotate-meta">'
            f'<span class="glass-cv-chip" style="margin-top:0;">'
            f"Góc xoay: {rotation}° · {rotated_image.width} × {rotated_image.height} px"
            f"</span></div>"
        )

    cropped_image, is_cropped = render_image_cropper(
        rotated_image, f"{image_id}_r{rotation}"
    )

    if is_cropped:
        with st.container(border=True):
            st.image(
                cropped_image,
                caption=f"Xem trước vùng câu hỏi sẽ đưa vào OCR ({cropped_image.width} × {cropped_image.height} px)",
                width="content",
            )

    image_rgb = np.array(cropped_image)
    image_bgr = image_rgb[:, :, ::-1].copy()

    # Chỉnh thông số OpenCV trực tiếp & xem trước theo thời gian thực
    render_section_header(
        "CV",
        "Chỉnh thông số OpenCV trực tiếp",
        "Kéo thanh trượt khử nhiễu và ngưỡng trắng đen để xem ảnh biến đổi ngay theo thời gian thực",
    )
    col_ctrl, col_live = st.columns([1, 1.15], gap="medium")
    with col_ctrl:
        with st.container(border=True):
            cv_mode = st.radio(
                "Chế độ ngưỡng trắng đen (Threshold)",
                options=["Adaptive", "Global", "Otsu"],
                horizontal=True,
                key="cv_mode",
            )
            cv_blur = st.slider(
                "Mức khử nhiễu (Gaussian Blur)",
                min_value=1,
                max_value=15,
                value=3,
                step=2,
                key="cv_blur",
                help="Giá trị 1 là tắt khử nhiễu; tăng dần để làm mịn nhiễu hạt trên nền giấy.",
            )

            cv_block = 21
            cv_c = 10
            cv_thresh = 140
            if cv_mode == "Adaptive":
                cv_block = st.slider(
                    "Vùng tính ngưỡng (Block Size)",
                    min_value=3,
                    max_value=51,
                    value=21,
                    step=2,
                    key="cv_block",
                )
                cv_c = st.slider(
                    "Độ nhạy ngưỡng trắng đen (C)",
                    min_value=-10,
                    max_value=30,
                    value=10,
                    step=1,
                    key="cv_c",
                    help="Tăng C để làm sạch nền xám/bóng mờ; giảm C để giữ nét chữ mảnh.",
                )
            elif cv_mode == "Global":
                cv_thresh = st.slider(
                    "Ngưỡng trắng đen (Threshold)",
                    min_value=0,
                    max_value=255,
                    value=140,
                    step=1,
                    key="cv_thresh",
                )

            live_proc, computed_t = apply_opencv_preprocess(
                image_bgr,
                blur_ksize=cv_blur,
                mode=cv_mode,
                block_size=cv_block,
                c_offset=cv_c,
                thresh_val=cv_thresh,
            )

            blur_label = "Tắt" if cv_blur == 1 else f"{cv_blur}×{cv_blur}"
            if cv_mode == "Adaptive":
                mode_summary = f"Adaptive (Block {cv_block}, C {cv_c})"
            elif cv_mode == "Global":
                mode_summary = f"Global (T = {cv_thresh})"
            else:
                otsu_txt = str(computed_t) if computed_t is not None else "Auto"
                mode_summary = f"Otsu (T tự động = {otsu_txt})"

            st.html(
                f'<div class="glass-cv-chip">'
                f"Blur: {html.escape(blur_label)} · {html.escape(mode_summary)}"
                f"</div>"
            )

            use_manual_cv = False
            if (not force_mock) and (modules.get("preprocess") is not None):
                use_manual_cv = st.checkbox(
                    "Dùng thông số chỉnh tay thay cho preprocess.py",
                    value=False,
                    key="cv_use_manual",
                )

    with col_live:
        with st.container(border=True):
            live_display = live_proc
            if live_display.ndim == 3 and live_display.shape[2] == 3:
                live_display = live_display[:, :, ::-1]
            st.image(
                live_display,
                caption="Xem trước OpenCV theo thời gian thực",
                width="stretch",
            )

    run_label = "Chạy Pipeline cho vùng đã cắt" if is_cropped else "Chạy Pipeline giải bài"
    run_btn = st.button(
        run_label,
        icon=":material/auto_awesome:",
        type="primary",
        width="stretch",
    )

    if run_btn:
        # -------------------------------------------------------------------
        # 4. Thực thi Pipeline theo từng bước & đo thời gian
        # -------------------------------------------------------------------
        timings: dict[str, float] = {}
        with st.status("Đang xử lý ảnh đề bài...", expanded=True) as status:
            # Bước 1: Tiền xử lý OpenCV
            st.write("1/5 Đang tiền xử lý ảnh (`preprocess.py`)...")
            t0 = time.perf_counter()
            if (not force_mock) and (modules.get("preprocess") is not None) and (not use_manual_cv):
                processed_img = modules["preprocess"].run(image_bgr)
            else:
                processed_img, _ = apply_opencv_preprocess(
                    image_bgr,
                    blur_ksize=cv_blur,
                    mode=cv_mode,
                    block_size=cv_block,
                    c_offset=cv_c,
                    thresh_val=cv_thresh,
                )
            timings["OpenCV"] = time.perf_counter() - t0

            # Bước 2: OCR
            st.write("2/5 Đang nhận diện văn bản (`tool1_ocr.py`)...")
            t0 = time.perf_counter()
            raw_text = get_runner("tool1_ocr", mock_ocr)(processed_img)
            timings["OCR"] = time.perf_counter() - t0

            # Bước 3: Tách từ khóa
            st.write("3/5 Đang làm sạch đề & tách từ khóa (`tool2_keywords.py`)...")
            t0 = time.perf_counter()
            query = get_runner("tool2_keywords", mock_keywords)(raw_text)
            timings["Keywords"] = time.perf_counter() - t0

            # Bước 4: Tìm kiếm
            st.write("4/5 Đang tìm kiếm lời giải (`tool3_search.py`)...")
            t0 = time.perf_counter()
            raw_results = get_runner("tool3_search", mock_search)(query)
            timings["Search"] = time.perf_counter() - t0

            # Bước 5: Hậu xử lý
            st.write("5/5 Đang lọc & xếp hạng kết quả (`postprocess.py`)...")
            t0 = time.perf_counter()
            final_results = get_runner("postprocess", mock_postprocess)(raw_results, raw_text)
            timings["Post-process"] = time.perf_counter() - t0

            total_time = sum(timings.values())
            status.update(
                label=f"Hoàn tất trong {total_time:.2f} giây!",
                state="complete",
                expanded=False,
            )

        display_proc = processed_img
        if display_proc.ndim == 3 and display_proc.shape[2] == 3:
            display_proc = display_proc[:, :, ::-1]  # BGR -> RGB để hiển thị đúng màu

        st.session_state["history_seq"] += 1
        push_history(
            {
                "id": st.session_state["history_seq"],
                "rev": 0,
                "timestamp": datetime.now().strftime("%H:%M:%S"),
                "label": make_history_label(str(query), str(raw_text)),
                "is_cropped": is_cropped,
                "orig_image": cropped_image.copy(),
                "proc_image": display_proc.copy(),
                "cv_params": {
                    "blur_ksize": cv_blur,
                    "mode": cv_mode,
                    "block_size": cv_block,
                    "c_offset": cv_c,
                    "thresh_val": cv_thresh,
                },
                "raw_text": str(raw_text),
                "query": str(query),
                "results": list(final_results),
                "timings": dict(timings),
                "total_time": total_time,
            }
        )
        just_ran = True

# ---------------------------------------------------------------------------
# 5. Lịch sử phiên làm việc (Sidebar) & Hiển thị kết quả trực quan
# ---------------------------------------------------------------------------
history_items = st.session_state["history"]
active_entry = get_selected_history()

with st.sidebar:
    st.html(
        f"""
        <div class="glass-history-header">
            <div class="glass-sidebar-label">Lịch sử phiên làm việc</div>
            <span class="glass-history-count">{len(history_items)}</span>
        </div>
        """
    )
    if not history_items:
        st.html(
            """
            <div class="glass-history-empty">
                Chưa có câu nào được giải trong phiên này. Chạy pipeline để lưu nhanh tại đây.
            </div>
            """
        )
    else:
        for item in history_items:
            is_active = active_entry is not None and item["id"] == active_entry["id"]
            st.button(
                f"{item['timestamp'][:5]} · {item['label']}",
                key=f"hist_btn_{item['id']}",
                type="primary" if is_active else "secondary",
                width="stretch",
                on_click=_select_history,
                args=(item["id"],),
            )
        st.button(
            "Xóa lịch sử phiên",
            icon=":material/delete_sweep:",
            key="hist_clear_btn",
            type="secondary",
            width="stretch",
            on_click=_clear_history,
        )

if active_entry is not None:
    render_pipeline_results(active_entry, from_history=not just_ran)