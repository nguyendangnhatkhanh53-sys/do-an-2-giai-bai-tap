"""
tool3_search.py (Dũng) — Tìm kiếm lời giải theo từ khóa.

Quy ước với app.py:
    run(query: str) -> list[dict[str, str]]
    Mỗi phần tử gồm: {"title": str, "link": str, "snippet": str}

Thứ tự nguồn tìm kiếm tự động:
1. Serper API (Google Search thật) nếu có SERPER_API_KEY
2. Google Custom Search JSON API nếu có GOOGLE_API_KEY và GOOGLE_CSE_ID
3. Tavily Search API nếu có TAVILY_API_KEY
4. Chế độ không cần API key (fallback): làm sạch dấu chỗ trống (..... / ____)
   và trả về bộ link tìm kiếm trực tiếp trên Google, VietJack, Loigiaihay, Hoc247.
"""

from __future__ import annotations

import os
import re
from urllib.parse import quote_plus

import requests

_TIMEOUT = 10
_BLANKS_RE = re.compile(r"[._…]{2,}")


def _normalize_search_query(query: str) -> str:
    cleaned = _BLANKS_RE.sub(" ", query or "")
    return " ".join(cleaned.split()).strip()


def _search_serper(query: str, max_results: int, api_key: str) -> list[dict[str, str]]:
    resp = requests.post(
        "https://google.serper.dev/search",
        headers={"X-API-KEY": api_key, "Content-Type": "application/json"},
        json={"q": query, "gl": "vn", "hl": "vi", "num": max_results},
        timeout=_TIMEOUT,
    )
    resp.raise_for_status()
    data = resp.json()

    results: list[dict[str, str]] = []
    answer_box = data.get("answerBox") or {}
    if answer_box.get("answer") or answer_box.get("snippet"):
        results.append(
            {
                "title": answer_box.get("title") or f"Tóm tắt nhanh: {query}",
                "link": answer_box.get("link") or f"https://www.google.com/search?q={quote_plus(query)}",
                "snippet": str(answer_box.get("answer") or answer_box.get("snippet") or ""),
            }
        )

    for item in data.get("organic", [])[:max_results]:
        link = str(item.get("link") or "").strip()
        if not link:
            continue
        results.append(
            {
                "title": str(item.get("title") or link),
                "link": link,
                "snippet": str(item.get("snippet") or ""),
            }
        )
    return results[:max_results]


def _search_google_cse(
    query: str, max_results: int, api_key: str, cse_id: str
) -> list[dict[str, str]]:
    resp = requests.get(
        "https://www.googleapis.com/customsearch/v1",
        params={
            "key": api_key,
            "cx": cse_id,
            "q": query,
            "lr": "lang_vi",
            "num": min(max_results, 10),
        },
        timeout=_TIMEOUT,
    )
    resp.raise_for_status()
    data = resp.json()

    results: list[dict[str, str]] = []
    for item in data.get("items", [])[:max_results]:
        link = str(item.get("link") or "").strip()
        if not link:
            continue
        results.append(
            {
                "title": str(item.get("title") or link),
                "link": link,
                "snippet": str(item.get("snippet") or ""),
            }
        )
    return results


def _search_tavily(query: str, max_results: int, api_key: str) -> list[dict[str, str]]:
    resp = requests.post(
        "https://api.tavily.com/search",
        json={
            "api_key": api_key,
            "query": query,
            "search_depth": "basic",
            "max_results": max_results,
        },
        timeout=_TIMEOUT,
    )
    resp.raise_for_status()
    data = resp.json()

    results: list[dict[str, str]] = []
    for item in data.get("results", [])[:max_results]:
        link = str(item.get("url") or "").strip()
        if not link:
            continue
        results.append(
            {
                "title": str(item.get("title") or link),
                "link": link,
                "snippet": str(item.get("content") or "")[:320],
            }
        )
    return results


def _build_direct_study_links(query: str) -> list[dict[str, str]]:
    encoded = quote_plus(query)
    return [
        {
            "title": f"Tìm lời giải trên Google: {query}",
            "link": f"https://www.google.com/search?q={encoded}",
            "snippet": "Mở trực tiếp kết quả tìm kiếm Google cho đúng câu hỏi vừa trích xuất.",
        },
        {
            "title": f"Tìm lời giải trên VietJack: {query}",
            "link": f"https://www.google.com/search?q={quote_plus(f'site:vietjack.com {query}')}",
            "snippet": "Lọc kết quả đáp án & giải thích chi tiết trên VietJack.",
        },
        {
            "title": f"Tìm lời giải trên Loigiaihay: {query}",
            "link": f"https://www.google.com/search?q={quote_plus(f'site:loigiaihay.com {query}')}",
            "snippet": "Lọc kết quả lời giải theo SGK và đề luyện thi trên Loigiaihay.",
        },
        {
            "title": f"Tìm bài tập tương tự trên Hoc247: {query}",
            "link": f"https://www.google.com/search?q={quote_plus(f'site:hoc247.net {query}')}",
            "snippet": "Tham khảo đáp án và các dạng câu hỏi tương tự trên Hoc247.",
        },
    ]


def run(query: str, max_results: int = 5) -> list[dict[str, str]]:
    """Tìm kiếm danh sách lời giải phù hợp cho câu truy vấn `query`."""
    cleaned_query = _normalize_search_query(query)
    if not cleaned_query:
        return []

    limit = max(1, min(int(max_results), 10))

    # 1. Serper API (Google Search)
    serper_key = os.getenv("SERPER_API_KEY", "").strip()
    if serper_key:
        try:
            res = _search_serper(cleaned_query, limit, serper_key)
            if res:
                return res
        except Exception:
            pass

    # 2. Google Custom Search API
    google_key = os.getenv("GOOGLE_API_KEY", "").strip()
    google_cse = os.getenv("GOOGLE_CSE_ID", "").strip()
    if google_key and google_cse:
        try:
            res = _search_google_cse(cleaned_query, limit, google_key, google_cse)
            if res:
                return res
        except Exception:
            pass

    # 3. Tavily Search API
    tavily_key = os.getenv("TAVILY_API_KEY", "").strip()
    if tavily_key:
        try:
            res = _search_tavily(cleaned_query, limit, tavily_key)
            if res:
                return res
        except Exception:
            pass

    # 4. Fallback không cần API key: bộ link tìm trực tiếp đúng nguồn học tập (không gọi Wikipedia lạc đề)
    # shortcut: chưa có search API key thì mở thẳng link Google/VietJack/Loigiaihay/Hoc247; thêm SERPER_API_KEY vào .env/Secrets để kéo trực tiếp kết quả Google vào thẻ
    return _build_direct_study_links(cleaned_query)[:limit]
