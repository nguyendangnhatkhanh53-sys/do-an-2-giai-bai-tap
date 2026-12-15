"""Interactive Glassify drag-to-crop component using Streamlit Components v2."""

from __future__ import annotations

import base64
import io
from typing import Any

import streamlit as st
from PIL import Image

FULL_BOX: dict[str, float] = {"x": 0.0, "y": 0.0, "w": 1.0, "h": 1.0}

_CROPPER_HTML = """
<div class="gc-wrap">
    <div class="gc-bar">
        <div class="gc-hint">Kéo khung xanh hoặc kéo vẽ vùng mới trên ảnh để chọn đúng 1 câu hỏi</div>
        <div class="gc-actions">
            <span class="gc-size" data-role="size">Toàn bộ ảnh</span>
            <button type="button" class="gc-reset" data-role="reset">Chọn toàn bộ ảnh</button>
        </div>
    </div>
    <div class="gc-stage">
        <div class="gc-canvas" data-role="canvas">
            <img class="gc-img" data-role="img" alt="Ảnh đề bài để cắt vùng câu hỏi" draggable="false" />
            <div class="gc-box" data-role="box">
                <div class="gc-grid-v gc-grid-v1"></div>
                <div class="gc-grid-v gc-grid-v2"></div>
                <div class="gc-grid-h gc-grid-h1"></div>
                <div class="gc-grid-h gc-grid-h2"></div>
                <span class="gc-handle gc-h-nw" data-handle="nw"></span>
                <span class="gc-handle gc-h-n" data-handle="n"></span>
                <span class="gc-handle gc-h-ne" data-handle="ne"></span>
                <span class="gc-handle gc-h-e" data-handle="e"></span>
                <span class="gc-handle gc-h-se" data-handle="se"></span>
                <span class="gc-handle gc-h-s" data-handle="s"></span>
                <span class="gc-handle gc-h-sw" data-handle="sw"></span>
                <span class="gc-handle gc-h-w" data-handle="w"></span>
            </div>
        </div>
    </div>
</div>
"""

_CROPPER_CSS = """
:host {
    display: block;
    font-family: 'Be Vietnam Pro', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    color: #0F172A;
}

.gc-wrap {
    border-radius: 20px;
    background: rgba(255, 255, 255, 0.56);
    backdrop-filter: blur(20px) saturate(185%);
    -webkit-backdrop-filter: blur(20px) saturate(185%);
    border: 1px solid rgba(255, 255, 255, 0.8);
    box-shadow: inset 0 1px 1px rgba(255, 255, 255, 0.92), 0 12px 34px rgba(30, 58, 138, 0.08);
    padding: 14px 16px 16px 16px;
    box-sizing: border-box;
}

.gc-bar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 10px;
    margin-bottom: 12px;
}

.gc-hint {
    font-size: 0.84rem;
    font-weight: 600;
    color: #334155;
}

.gc-actions {
    display: flex;
    align-items: center;
    gap: 8px;
    flex-wrap: wrap;
}

.gc-size {
    font-family: 'JetBrains Mono', ui-monospace, SFMono-Regular, monospace;
    font-size: 0.75rem;
    font-weight: 600;
    color: #1D4ED8;
    background: rgba(37, 99, 235, 0.11);
    border: 1px solid rgba(37, 99, 235, 0.22);
    border-radius: 999px;
    padding: 5px 11px;
    font-variant-numeric: tabular-nums;
}

.gc-reset {
    font-family: inherit;
    font-size: 0.78rem;
    font-weight: 600;
    color: #1E293B;
    background: rgba(255, 255, 255, 0.78);
    border: 1px solid rgba(148, 163, 184, 0.36);
    border-radius: 999px;
    padding: 5px 13px;
    cursor: pointer;
    transition: background 160ms ease, border-color 160ms ease, color 160ms ease;
}

.gc-reset:hover {
    background: #FFFFFF;
    border-color: #2563EB;
    color: #1D4ED8;
}

.gc-reset:focus-visible {
    outline: 2px solid #2563EB;
    outline-offset: 2px;
}

.gc-stage {
    display: flex;
    justify-content: center;
    align-items: center;
    padding: 12px;
    border-radius: 14px;
    background: rgba(15, 23, 42, 0.05);
    border: 1px solid rgba(255, 255, 255, 0.72);
    overflow: hidden;
}

.gc-canvas {
    position: relative;
    display: inline-block;
    max-width: 100%;
    line-height: 0;
    border-radius: 10px;
    overflow: hidden;
    user-select: none;
    -webkit-user-select: none;
    touch-action: none;
    cursor: crosshair;
    box-shadow: 0 8px 24px rgba(15, 23, 42, 0.14);
}

.gc-img {
    display: block;
    max-width: 100%;
    max-height: 520px;
    width: auto;
    height: auto;
    pointer-events: none;
}

.gc-box {
    position: absolute;
    box-sizing: border-box;
    border: 2px solid #2563EB;
    box-shadow:
        0 0 0 9999px rgba(15, 23, 42, 0.44),
        inset 0 0 0 1px rgba(255, 255, 255, 0.85);
    cursor: move;
}

.gc-grid-v, .gc-grid-h {
    position: absolute;
    background: rgba(255, 255, 255, 0.42);
    pointer-events: none;
}

.gc-grid-v { top: 0; bottom: 0; width: 1px; }
.gc-grid-v1 { left: 33.333%; }
.gc-grid-v2 { left: 66.666%; }
.gc-grid-h { left: 0; right: 0; height: 1px; }
.gc-grid-h1 { top: 33.333%; }
.gc-grid-h2 { top: 66.666%; }

.gc-handle {
    position: absolute;
    width: 14px;
    height: 14px;
    border-radius: 50%;
    background: #FFFFFF;
    border: 2.5px solid #2563EB;
    box-shadow: 0 2px 6px rgba(15, 23, 42, 0.28);
    box-sizing: border-box;
    transform: translate(-50%, -50%);
    z-index: 3;
}

.gc-handle::after {
    content: "";
    position: absolute;
    inset: -8px;
}

.gc-h-nw { left: 0%; top: 0%; cursor: nwse-resize; }
.gc-h-n  { left: 50%; top: 0%; cursor: ns-resize; }
.gc-h-ne { left: 100%; top: 0%; cursor: nesw-resize; }
.gc-h-e  { left: 100%; top: 50%; cursor: ew-resize; }
.gc-h-se { left: 100%; top: 100%; cursor: nwse-resize; }
.gc-h-s  { left: 50%; top: 100%; cursor: ns-resize; }
.gc-h-sw { left: 0%; top: 100%; cursor: nesw-resize; }
.gc-h-w  { left: 0%; top: 50%; cursor: ew-resize; }
"""

_CROPPER_JS = """
export default function(component) {
    const { data, setStateValue, parentElement } = component;
    if (!data || !data.image) return;

    const canvas = parentElement.querySelector('[data-role="canvas"]');
    const img = parentElement.querySelector('[data-role="img"]');
    const boxEl = parentElement.querySelector('[data-role="box"]');
    const sizeEl = parentElement.querySelector('[data-role="size"]');
    const resetBtn = parentElement.querySelector('[data-role="reset"]');
    if (!canvas || !img || !boxEl) return;

    const MIN_SIZE = 0.04;
    const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
    const round4 = (v) => Math.round(v * 10000) / 10000;

    if (!parentElement._gc) {
        parentElement._gc = {
            imageId: null,
            imgW: data.imgWidth || 1,
            imgH: data.imgHeight || 1,
            box: { x: 0, y: 0, w: 1, h: 1 },
            drag: null,
            setStateValue,
            initialized: false,
        };
    }
    const st = parentElement._gc;
    st.setStateValue = setStateValue;
    st.imgW = data.imgWidth || 1;
    st.imgH = data.imgHeight || 1;

    function normalizeBox(b) {
        if (!b || typeof b.x !== 'number') return { x: 0, y: 0, w: 1, h: 1 };
        const w = clamp(b.w, MIN_SIZE, 1);
        const h = clamp(b.h, MIN_SIZE, 1);
        const x = clamp(b.x, 0, 1 - w);
        const y = clamp(b.y, 0, 1 - h);
        return { x: round4(x), y: round4(y), w: round4(w), h: round4(h) };
    }

    function isFullBox(b) {
        return b.w >= 0.995 && b.h >= 0.995 && b.x <= 0.005 && b.y <= 0.005;
    }

    function renderBox() {
        const b = st.box;
        boxEl.style.left = (b.x * 100) + '%';
        boxEl.style.top = (b.y * 100) + '%';
        boxEl.style.width = (b.w * 100) + '%';
        boxEl.style.height = (b.h * 100) + '%';

        const pxW = Math.max(1, Math.round(b.w * st.imgW));
        const pxH = Math.max(1, Math.round(b.h * st.imgH));
        const pct = Math.round(b.w * b.h * 100);
        const isFull = isFullBox(b);
        boxEl.style.cursor = isFull ? 'crosshair' : 'move';
        if (sizeEl) {
            sizeEl.textContent = isFull
                ? `Toàn bộ ảnh (${st.imgW} × ${st.imgH} px)`
                : `Vùng cắt: ${pxW} × ${pxH} px (${pct}%)`;
        }
    }

    function commitBox() {
        st.box = normalizeBox(st.box);
        renderBox();
        st.setStateValue('box', { ...st.box });
    }

    if (st.imageId !== data.imageId) {
        st.imageId = data.imageId;
        img.src = data.image;
        st.box = normalizeBox(data.box);
    }
    renderBox();

    if (st.initialized) return;
    st.initialized = true;

    function getPointerNorm(e) {
        const rect = canvas.getBoundingClientRect();
        if (!rect.width || !rect.height) return { nx: 0, ny: 0, rect };
        return {
            nx: clamp((e.clientX - rect.left) / rect.width, 0, 1),
            ny: clamp((e.clientY - rect.top) / rect.height, 0, 1),
            rect,
        };
    }

    canvas.addEventListener('pointerdown', (e) => {
        if (e.button !== 0) return;
        e.preventDefault();
        const { nx, ny } = getPointerNorm(e);
        const target = e.target;
        const handle = target && target.dataset ? target.dataset.handle : null;

        if (handle) {
            st.drag = { mode: 'resize', handle, startX: nx, startY: ny, orig: { ...st.box }, moved: false };
        } else if (target === boxEl && !isFullBox(st.box)) {
            st.drag = { mode: 'move', startX: nx, startY: ny, orig: { ...st.box }, moved: false };
        } else {
            st.drag = { mode: 'draw', startX: nx, startY: ny, orig: { ...st.box }, moved: false };
        }
        try { canvas.setPointerCapture(e.pointerId); } catch (_) {}
    });

    canvas.addEventListener('pointermove', (e) => {
        if (!st.drag) return;
        const { nx, ny } = getPointerNorm(e);
        const d = st.drag;
        const dx = nx - d.startX;
        const dy = ny - d.startY;
        if (Math.abs(dx) > 0.005 || Math.abs(dy) > 0.005) d.moved = true;

        const o = d.orig;
        if (d.mode === 'move') {
            st.box = {
                x: clamp(o.x + dx, 0, 1 - o.w),
                y: clamp(o.y + dy, 0, 1 - o.h),
                w: o.w,
                h: o.h,
            };
        } else if (d.mode === 'draw') {
            if (!d.moved) return;
            const x1 = Math.min(d.startX, nx);
            const y1 = Math.min(d.startY, ny);
            const x2 = Math.max(d.startX, nx);
            const y2 = Math.max(d.startY, ny);
            st.box = {
                x: x1,
                y: y1,
                w: Math.max(MIN_SIZE, Math.min(1 - x1, x2 - x1)),
                h: Math.max(MIN_SIZE, Math.min(1 - y1, y2 - y1)),
            };
        } else if (d.mode === 'resize') {
            let left = o.x;
            let top = o.y;
            let right = o.x + o.w;
            let bottom = o.y + o.h;
            if (d.handle.includes('w')) left = clamp(nx, 0, right - MIN_SIZE);
            if (d.handle.includes('e')) right = clamp(nx, left + MIN_SIZE, 1);
            if (d.handle.includes('n')) top = clamp(ny, 0, bottom - MIN_SIZE);
            if (d.handle.includes('s')) bottom = clamp(ny, top + MIN_SIZE, 1);
            st.box = { x: left, y: top, w: right - left, h: bottom - top };
        }
        renderBox();
    });

    function endDrag(e) {
        if (!st.drag) return;
        const wasMoved = st.drag.moved;
        st.drag = null;
        try { canvas.releasePointerCapture(e.pointerId); } catch (_) {}
        if (wasMoved) commitBox();
    }

    canvas.addEventListener('pointerup', endDrag);
    canvas.addEventListener('pointercancel', endDrag);

    if (resetBtn) {
        resetBtn.addEventListener('click', () => {
            st.box = { x: 0, y: 0, w: 1, h: 1 };
            commitBox();
        });
    }
}
"""

_cropper_component = st.components.v2.component(
    "glassify_image_cropper",
    html=_CROPPER_HTML,
    css=_CROPPER_CSS,
    js=_CROPPER_JS,
    isolate_styles=True,
)


def is_cropped_box(box: dict[str, Any] | None) -> bool:
    if not isinstance(box, dict):
        return False
    try:
        x = float(box.get("x", 0.0))
        y = float(box.get("y", 0.0))
        w = float(box.get("w", 1.0))
        h = float(box.get("h", 1.0))
    except (TypeError, ValueError):
        return False
    return x > 0.005 or y > 0.005 or w < 0.995 or h < 0.995


def crop_pil_image(image: Image.Image, box: dict[str, Any] | None) -> Image.Image:
    """Crop full-resolution PIL image from normalized 0..1 box safely."""
    if not isinstance(box, dict):
        return image
    try:
        x = max(0.0, min(1.0, float(box.get("x", 0.0))))
        y = max(0.0, min(1.0, float(box.get("y", 0.0))))
        w = max(0.0, min(1.0 - x, float(box.get("w", 1.0))))
        h = max(0.0, min(1.0 - y, float(box.get("h", 1.0))))
    except (TypeError, ValueError):
        return image

    img_w, img_h = image.size
    left = int(round(x * img_w))
    top = int(round(y * img_h))
    right = int(round((x + w) * img_w))
    bottom = int(round((y + h) * img_h))

    # Guard against degenerate/tiny crops that would break OpenCV/OCR
    min_w = min(16, img_w)
    min_h = min(16, img_h)
    if (right - left) < min_w or (bottom - top) < min_h:
        return image
    return image.crop((left, top, right, bottom))


def _encode_preview_data_url(image: Image.Image, max_side: int = 1280) -> str:
    preview = image.copy()
    preview.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    preview.save(buf, format="JPEG", quality=88)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def render_image_cropper(image: Image.Image, image_id: str) -> tuple[Image.Image, bool]:
    """Mount interactive cropper and return (cropped_pil_image, is_cropped)."""
    result = _cropper_component(
        key=f"glass_cropper_{image_id}",
        data={
            "image": _encode_preview_data_url(image),
            "imageId": image_id,
            "imgWidth": image.width,
            "imgHeight": image.height,
            "box": FULL_BOX,
        },
        default={"box": FULL_BOX},
        on_box_change=lambda: None,
        width="stretch",
        height="content",
    )
    box = result.box if result is not None and hasattr(result, "box") else FULL_BOX
    cropped = crop_pil_image(image, box)
    return cropped, is_cropped_box(box)
