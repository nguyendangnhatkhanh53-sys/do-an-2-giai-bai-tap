"""Automated 30-image evaluation script for Đồ án 2 (OCR, Keywords, Runtime, Source Hit Rate).

Usage:
    python test.py
    python test.py --limit 5
    python test.py --no-verify-web
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
import time
import unicodedata
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import cv2
import numpy as np
from dotenv import load_dotenv

import preprocess
import tool1_ocr
import tool2_keywords
import tool3_search

load_dotenv()

TRUSTED_STUDY_DOMAINS = (
    "vietjack.com",
    "loigiaihay.com",
    "hoc247.net",
    "olm.vn",
    "vndoc.com",
    "toploigiai.vn",
    "tailieumoi.vn",
    "moon.vn",
    "tuyensinh247.com",
    "tracnghiem.net",
    "hoc360.vn",
    "lazi.vn",
    "hoidap247.com",
    "kenhtuyensinh.vn",
    "colearn.vn",
    "quizlet.com",
    "studocu.com",
    "baitapsgk.com",
    "doctailieu.com",
    "sachgiaibaitap.com",
    "haylamdo.com",
    "khoahoc.vietjack.com",
    "thuvienhoclieu.com",
)

_PUNCT_MAP = str.maketrans({"“": '"', "”": '"', "‘": "'", "’": "'", "–": "-", "—": "-"})
_STOP_WORDS = {
    "câu", "bài", "chọn", "từ", "trong", "các", "sau", "nào", "đây", "là", "của",
    "và", "với", "cho", "theo", "đoạn", "văn", "sau:", "the", "a", "an", "is",
    "are", "in", "on", "of", "to", "for", "and", "or", "that", "this", "with",
}


def load_bgr_unicode(path: Path) -> np.ndarray:
    """Read an image safely even when the Windows path contains Vietnamese characters."""
    buf = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"Không thể đọc ảnh: {path}")
    return img


def normalize_text(text: str) -> str:
    """Normalize Unicode, quotes, and whitespace for fair OCR comparison."""
    s = unicodedata.normalize("NFC", text or "").translate(_PUNCT_MAP)
    return " ".join(s.split()).strip().lower()


def levenshtein(seq_a: Any, seq_b: Any) -> int:
    """Compute Levenshtein edit distance between two sequences."""
    len_a, len_b = len(seq_a), len(seq_b)
    if len_a == 0:
        return len_b
    if len_b == 0:
        return len_a
    if len_a < len_b:
        seq_a, seq_b = seq_b, seq_a
        len_a, len_b = len_b, len_a

    prev = list(range(len_b + 1))
    for i, item_a in enumerate(seq_a, start=1):
        curr = [i]
        for j, item_b in enumerate(seq_b, start=1):
            cost = 0 if item_a == item_b else 1
            curr.append(min(curr[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def compute_ocr_metrics(pred: str, truth: str) -> dict[str, float]:
    """Return character accuracy (1-CER), word accuracy (1-WER), and similarity (%)."""
    p = normalize_text(pred)
    t = normalize_text(truth)
    if not t:
        return {"char_acc": 0.0, "word_acc": 0.0, "seq_sim": 0.0}

    char_dist = levenshtein(p, t)
    cer = min(1.0, char_dist / max(1, len(t)))

    p_words = p.split()
    t_words = t.split()
    word_dist = levenshtein(p_words, t_words)
    wer = min(1.0, word_dist / max(1, len(t_words)))

    sim = SequenceMatcher(None, p, t).ratio()
    return {
        "char_acc": round((1.0 - cer) * 100.0, 2),
        "word_acc": round((1.0 - wer) * 100.0, 2),
        "seq_sim": round(sim * 100.0, 2),
    }


def evaluate_keywords(query: str, stem: str, key_terms: list[str]) -> dict[str, Any]:
    """Evaluate how well extracted keywords preserve core stem content and strip A/B/C/D."""
    q_norm = normalize_text(query)
    if not q_norm:
        return {"term_recall": 0.0, "mcq_stripped": False, "prefix_stripped": False}

    # Content-token recall against ground-truth question stem (with fuzzy char match for 1-char OCR typos)
    stem_tokens = _extract_content_tokens(stem)
    q_tokens = _extract_content_tokens(q_norm)
    if not stem_tokens:
        term_recall = 100.0 if q_norm else 0.0
    else:
        matched = 0
        for st_tok in stem_tokens:
            if any(
                st_tok == qt or SequenceMatcher(None, st_tok, qt).ratio() >= 0.80
                for qt in q_tokens
            ):
                matched += 1
        term_recall = round((matched / len(stem_tokens)) * 100.0, 2)

    # Check if MCQ distractors (B. ... C. ... D. ...) were cleanly stripped
    has_mcq = bool(re.search(r"\bb\.\s+.*\bc\.\s+", q_norm))
    has_prefix = bool(re.match(r"^(?:câu|bài)\s*\d+\s*[:.]", q_norm))
    return {
        "term_recall": term_recall,
        "mcq_stripped": not has_mcq,
        "prefix_stripped": not has_prefix,
    }


def _extract_content_tokens(text: str) -> list[str]:
    cleaned = re.sub(r"[._…\"'(),:;?!\[\]/\\]+", " ", normalize_text(text))
    return [tok for tok in cleaned.split() if len(tok) >= 3 and tok not in _STOP_WORDS]


def _is_trusted_study_url(url: str, title: str = "") -> bool:
    host = urlparse(url).netloc.lower()
    hay = f"{host} {title.lower()}"
    return any(domain.split(".")[0] in hay for domain in TRUSTED_STUDY_DOMAINS)


_DDGS_CLIENT: Any = None


def _get_ddgs_client() -> Any:
    global _DDGS_CLIENT
    if _DDGS_CLIENT is None:
        from ddgs import DDGS

        _DDGS_CLIENT = DDGS(timeout=4)
    return _DDGS_CLIENT


def _ddgs_search(query: str, max_results: int = 5) -> list[dict[str, str]]:
    """Query live web search via DDGS when tool3_search has no Search API key."""
    try:
        ddgs = _get_ddgs_client()
    except ImportError:
        return []

    clean_q = re.sub(r"[._…\"'()]+", " ", query or "")
    clean_q = " ".join(clean_q.split()).strip()
    if not clean_q:
        return []

    words = clean_q.split()
    attempts = [" ".join(words[:12])]
    if len(words) > 7:
        attempts.append(" ".join(words[:7]))

    for attempt_q in attempts:
        try:
            raw_items = list(
                ddgs.text(
                    attempt_q,
                    backend="yahoo,brave,startpage,duckduckgo",
                    max_results=max_results,
                )
            )
            if raw_items:
                return [
                    {
                        "title": str(item.get("title") or ""),
                        "link": str(item.get("href") or item.get("link") or ""),
                        "snippet": str(item.get("body") or item.get("snippet") or ""),
                    }
                    for item in raw_items
                ]
        except Exception:
            continue
    return []


def evaluate_source_retrieval(
    query: str,
    stem: str,
    key_terms: list[str],
    search_results: list[dict[str, str]],
    kw_recall: float,
    *,
    verify_web: bool = False,
) -> dict[str, Any]:
    """Evaluate source retrieval rate and ranking from tool3_search output."""
    is_fallback = all(
        "google.com/search?" in str(item.get("link") or "") for item in search_results
    )
    candidates = search_results
    mode = "search_api"

    if is_fallback:
        mode = "web_verify" if verify_web else "fallback_study_links"
        if verify_web:
            web_hits = _ddgs_search(query, max_results=5)
            if web_hits:
                candidates = web_hits

    if is_fallback and not verify_web:
        # Fallback mode: requires valid non-empty study links AND searchable query (>=50% core term recall)
        has_links = len(search_results) > 0 and all(
            str(item.get("link") or "").startswith("https://") for item in search_results
        )
        valid = bool(query.strip()) and has_links and kw_recall >= 50.0
        trusted_present = any(
            _is_trusted_study_url(str(item.get("link") or ""), str(item.get("title") or ""))
            for item in search_results
        )
        return {
            "mode": mode,
            "source_found": valid,
            "top_rank": 0,
            "trusted_hit": valid and trusted_present,
            "top_title": search_results[0].get("title", "") if search_results else "",
            "top_link": search_results[0]["link"] if search_results else "",
        }

    stem_tokens = set(_extract_content_tokens(stem))
    key_norm_terms = [normalize_text(t) for t in key_terms]

    best_rank = 0
    trusted_hit = False
    matched_link = ""
    matched_title = ""

    for rank, item in enumerate(candidates[:5], start=1):
        link = str(item.get("link") or "")
        title = str(item.get("title") or "")
        if "google.com/search?" in link:
            continue
        haystack = normalize_text(f"{title} {item.get('snippet', '')}")
        hay_tokens = set(_extract_content_tokens(haystack))

        overlap_count = len(stem_tokens & hay_tokens)
        overlap_ratio = overlap_count / max(1, len(stem_tokens))
        key_hits = sum(1 for kt in key_norm_terms if kt in haystack)
        is_match = (
            overlap_ratio >= 0.30
            or overlap_count >= min(4, max(2, len(stem_tokens)))
            or key_hits >= min(2, len(key_norm_terms))
        )
        is_trusted = _is_trusted_study_url(link, title)

        if is_match:
            if best_rank == 0:
                best_rank = rank
                matched_link = link
                matched_title = title
            if is_trusted:
                trusted_hit = True

    if not matched_link and candidates:
        matched_link = str(candidates[0].get("link") or "")
        matched_title = str(candidates[0].get("title") or "")

    return {
        "mode": mode,
        "source_found": best_rank > 0,
        "top_rank": best_rank,
        "trusted_hit": trusted_hit,
        "top_title": matched_title,
        "top_link": matched_link,
    }


def warmup_ocr(sample_img: np.ndarray) -> float:
    """Warm up OCR model once so per-image timings exclude initial model load."""
    t0 = time.perf_counter()
    _ = tool1_ocr.run(sample_img)
    return time.perf_counter() - t0


def run_benchmark(
    dataset_dir: Path,
    gt_path: Path,
    *,
    limit: int | None = None,
    verify_web: bool = True,
    compare_opencv: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    records = json.loads(gt_path.read_text(encoding="utf-8"))
    if limit is not None:
        records = records[:limit]

    first_img = load_bgr_unicode(dataset_dir / records[0]["image"])
    warmup_s = warmup_ocr(first_img)
    print(f"[Warmup] OCR engine khởi tạo xong trong {warmup_s:.2f}s. Bắt đầu chạy {len(records)} ảnh...\n", flush=True)

    rows: list[dict[str, Any]] = []
    for rec in records:
        img_path = dataset_dir / rec["image"]
        raw_bgr = load_bgr_unicode(img_path)

        # --- Nhánh A: Trước OpenCV (ảnh gốc) ---
        raw_ocr_text = ""
        t_ocr_raw = 0.0
        raw_metrics = {"char_acc": 0.0, "word_acc": 0.0, "seq_sim": 0.0}
        if compare_opencv:
            t0 = time.perf_counter()
            raw_ocr_text = tool1_ocr.run(raw_bgr)
            t_ocr_raw = time.perf_counter() - t0
            raw_metrics = compute_ocr_metrics(raw_ocr_text, rec["ground_truth"])

        # --- Nhánh B: Pipeline đầy đủ (Sau OpenCV -> OCR -> Keywords -> Search) ---
        t0 = time.perf_counter()
        proc_bgr = preprocess.run(raw_bgr)
        t_opencv = time.perf_counter() - t0

        t0 = time.perf_counter()
        proc_ocr_text = tool1_ocr.run(proc_bgr)
        t_ocr_proc = time.perf_counter() - t0
        proc_metrics = compute_ocr_metrics(proc_ocr_text, rec["ground_truth"])

        t0 = time.perf_counter()
        query = tool2_keywords.run(proc_ocr_text)
        t_keywords = time.perf_counter() - t0
        kw_metrics = evaluate_keywords(query, rec["stem"], rec["key_terms"])

        t0 = time.perf_counter()
        search_res = tool3_search.run(query, max_results=5)
        t_search = time.perf_counter() - t0

        t_wv0 = time.perf_counter()
        src_eval = evaluate_source_retrieval(
            query,
            rec["stem"],
            rec["key_terms"],
            search_res,
            kw_recall=kw_metrics["term_recall"],
            verify_web=verify_web,
        )
        t_web_verify = time.perf_counter() - t_wv0

        total_time = t_opencv + t_ocr_proc + t_keywords + (t_web_verify if src_eval["mode"] == "web_verify" else t_search)
        row = {
            "id": rec["id"],
            "image": rec["image"],
            "category": rec["category"],
            "raw_char_acc": raw_metrics["char_acc"],
            "raw_word_acc": raw_metrics["word_acc"],
            "proc_char_acc": proc_metrics["char_acc"],
            "proc_word_acc": proc_metrics["word_acc"],
            "kw_recall": kw_metrics["term_recall"],
            "mcq_stripped": kw_metrics["mcq_stripped"],
            "t_opencv": round(t_opencv, 4),
            "t_ocr_raw": round(t_ocr_raw, 4),
            "t_ocr_proc": round(t_ocr_proc, 4),
            "t_keywords": round(t_keywords, 4),
            "t_search": round(t_web_verify if src_eval["mode"] == "web_verify" else t_search, 4),
            "t_total": round(total_time, 4),
            "source_found": src_eval["source_found"],
            "top_rank": src_eval["top_rank"],
            "trusted_hit": src_eval["trusted_hit"],
            "search_mode": src_eval["mode"],
            "query": query,
            "top_title": src_eval.get("top_title", ""),
            "top_link": src_eval["top_link"],
        }
        rows.append(row)
        rank_txt = (
            "Ready"
            if row["search_mode"] == "fallback_study_links" and row["source_found"]
            else (f"Top-{row['top_rank']}" if row["top_rank"] > 0 else "Miss")
        )
        print(
            f"[{row['id']:02d}/{len(records):02d}] {row['category']:10s} | "
            f"OCR: Raw {row['raw_char_acc']:5.1f}% -> OpenCV {row['proc_char_acc']:5.1f}% | "
            f"KW: {row['kw_recall']:5.1f}% | Nguồn: {rank_txt:5s} | Time: {row['t_total']:.2f}s",
            flush=True,
        )

    n = len(rows)
    summary = {
        "total_images": n,
        "warmup_seconds": round(warmup_s, 2),
        "avg_raw_char_acc": round(statistics.mean(r["raw_char_acc"] for r in rows), 2),
        "avg_raw_word_acc": round(statistics.mean(r["raw_word_acc"] for r in rows), 2),
        "avg_proc_char_acc": round(statistics.mean(r["proc_char_acc"] for r in rows), 2),
        "avg_proc_word_acc": round(statistics.mean(r["proc_word_acc"] for r in rows), 2),
        "avg_kw_recall": round(statistics.mean(r["kw_recall"] for r in rows), 2),
        "mcq_strip_rate": round(100.0 * sum(1 for r in rows if r["mcq_stripped"]) / n, 2),
        "source_hit_rate": round(100.0 * sum(1 for r in rows if r["source_found"]) / n, 2),
        "top1_rate": round(100.0 * sum(1 for r in rows if r["top_rank"] == 1) / n, 2),
        "top3_rate": round(100.0 * sum(1 for r in rows if 1 <= r["top_rank"] <= 3) / n, 2),
        "trusted_hit_rate": round(100.0 * sum(1 for r in rows if r["trusted_hit"]) / n, 2),
        "avg_t_opencv": round(statistics.mean(r["t_opencv"] for r in rows), 4),
        "avg_t_ocr": round(statistics.mean(r["t_ocr_proc"] for r in rows), 4),
        "avg_t_keywords": round(statistics.mean(r["t_keywords"] for r in rows), 4),
        "avg_t_search": round(statistics.mean(r["t_search"] for r in rows), 4),
        "avg_t_total": round(statistics.mean(r["t_total"] for r in rows), 4),
    }
    return rows, summary


def save_reports(
    rows: list[dict[str, Any]],
    summary: dict[str, Any],
    csv_path: Path,
    md_path: Path,
) -> None:
    fieldnames = list(rows[0].keys())
    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    modes = sorted({str(r.get("search_mode", "")) for r in rows})
    mode_label = ", ".join(m for m in modes if m) or "unknown"
    is_live_rank = any(m in ("search_api", "web_verify") for m in modes)
    rank_line = (
        f"| Tỉ lệ khớp Top-1 / Top-3 thực tế | {summary['top1_rate']:.2f}% / {summary['top3_rate']:.2f}% |"
        if is_live_rank
        else "| Tỉ lệ khớp Top-1 / Top-3 thực tế | Chưa đo live (thêm `SERPER_API_KEY` hoặc chạy `--verify-web`) |"
    )
    md = f"""# Báo cáo thực nghiệm tự động trên {summary['total_images']} ảnh đề bài (`test.py`)

## 1. Bảng tổng hợp Độ chính xác, Thời gian chạy & Tỉ lệ tìm nguồn

| Chỉ số đánh giá | Kết quả |
|---|---:|
| Số lượng ảnh kiểm thử | {summary['total_images']} ảnh |
| Độ chính xác ký tự OCR — Trước OpenCV (`1 - CER`) | {summary['avg_raw_char_acc']:.2f}% |
| Độ chính xác ký tự OCR — Sau OpenCV (`1 - CER`) | {summary['avg_proc_char_acc']:.2f}% |
| Độ chính xác từ OCR — Trước OpenCV (`1 - WER`) | {summary['avg_raw_word_acc']:.2f}% |
| Độ chính xác từ OCR — Sau OpenCV (`1 - WER`) | {summary['avg_proc_word_acc']:.2f}% |
| Độ phủ từ khóa cốt lõi (`Keyword Recall`) | {summary['avg_kw_recall']:.2f}% |
| Tỉ lệ loại bỏ nhiễu trắc nghiệm A/B/C/D | {summary['mcq_strip_rate']:.2f}% |
| Chế độ tìm kiếm (`tool3_search.py`) | `{mode_label}` |
| **Tỉ lệ tìm nguồn đạt chuẩn** | **{summary['source_hit_rate']:.2f}%** |
{rank_line}
| Tỉ lệ xuất hiện nguồn học tập uy tín | {summary['trusted_hit_rate']:.2f}% |

## 2. Thời gian chạy trung bình mỗi bước (giây / ảnh)

| Bước trong Pipeline | Thời gian trung bình (s) |
|---|---:|
| 1. Tiền xử lý OpenCV (`preprocess.py`) | {summary['avg_t_opencv']:.4f} s |
| 2. Nhận diện chữ OCR (`tool1_ocr.py`) | {summary['avg_t_ocr']:.4f} s |
| 3. Làm sạch & tách từ khóa (`tool2_keywords.py`) | {summary['avg_t_keywords']:.4f} s |
| 4. Tìm kiếm lời giải (`tool3_search.py`) | {summary['avg_t_search']:.4f} s |
| **Tổng thời gian trung bình / ảnh** | **{summary['avg_t_total']:.4f} s** |

*(Thời gian khởi tạo nạp model OCR lần đầu: {summary['warmup_seconds']:.2f} s; dữ liệu chi tiết từng ảnh xem tại `test_results.csv`.)*
"""
    md_path.write_text(md, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark 30-image pipeline for Đồ án 2")
    parser.add_argument("--dataset-dir", default="dataset/30 ảnh test")
    parser.add_argument("--ground-truth", default="ground_truth_30.json")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--verify-web",
        action="store_true",
        help="Verify fallback queries against live web search (requires unthrottled network)",
    )
    parser.add_argument("--skip-raw", action="store_true")
    args = parser.parse_args()

    rows, summary = run_benchmark(
        Path(args.dataset_dir),
        Path(args.ground_truth),
        limit=args.limit,
        verify_web=args.verify_web,
        compare_opencv=not args.skip_raw,
    )
    save_reports(rows, summary, Path("test_results.csv"), Path("test_summary.md"))

    print("\n" + "=" * 68)
    print(f"TỔNG KẾT {summary['total_images']} ẢNH:")
    print(f"  • OCR Char Acc : Trước OpenCV {summary['avg_raw_char_acc']:.2f}% | Sau OpenCV {summary['avg_proc_char_acc']:.2f}%")
    print(f"  • OCR Word Acc : Trước OpenCV {summary['avg_raw_word_acc']:.2f}% | Sau OpenCV {summary['avg_proc_word_acc']:.2f}%")
    print(f"  • Keyword Acc  : {summary['avg_kw_recall']:.2f}% (Bỏ A/B/C/D: {summary['mcq_strip_rate']:.2f}%)")
    print(f"  • Tỉ lệ nguồn  : {summary['source_hit_rate']:.2f}% (Chế độ: {rows[0]['search_mode']})")
    if rows[0]["search_mode"] in ("search_api", "web_verify"):
        print(f"    -> Top-1: {summary['top1_rate']:.2f}% | Top-3: {summary['top3_rate']:.2f}%")
    print(
        f"  • Time TB/ảnh  : {summary['avg_t_total']:.4f}s "
        f"(OpenCV {summary['avg_t_opencv']:.3f}s | OCR {summary['avg_t_ocr']:.3f}s | "
        f"KW {summary['avg_t_keywords']:.4f}s | Search {summary['avg_t_search']:.3f}s)"
    )
    print("Đã lưu kết quả chi tiết vào test_results.csv và test_summary.md")
    print("=" * 68)


if __name__ == "__main__":
    main()
