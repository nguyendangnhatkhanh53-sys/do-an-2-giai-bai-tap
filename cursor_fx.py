"""Interactive glowing cursor, light trail, and Glassify card-sheen FX."""

from __future__ import annotations

import streamlit as st

_CURSOR_FX_JS = """
export default function() {
    if (typeof window === 'undefined' || typeof document === 'undefined') return;
    if (window.__glassCursorFX) return;

    const reducedMotion = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    const hasFinePointer = !window.matchMedia || window.matchMedia('(any-pointer: fine)').matches;
    if (reducedMotion || !hasFinePointer) return;

    // Inject global styles once
    const styleId = 'glassify-cursor-fx-style';
    if (!document.getElementById(styleId)) {
        const style = document.createElement('style');
        style.id = styleId;
        style.textContent = `
            .gfx-spotlight {
                position: fixed;
                inset: 0;
                pointer-events: none;
                z-index: 1;
                opacity: 0;
                transition: opacity 320ms ease;
                background: radial-gradient(
                    440px circle at var(--gfx-x, -500px) var(--gfx-y, -500px),
                    rgba(59, 130, 246, 0.16) 0%,
                    rgba(6, 182, 212, 0.10) 32%,
                    rgba(139, 92, 246, 0.05) 54%,
                    rgba(255, 255, 255, 0) 74%
                );
            }
            .gfx-canvas {
                position: fixed;
                inset: 0;
                width: 100vw;
                height: 100vh;
                pointer-events: none;
                z-index: 999990;
            }
            .gfx-ring {
                position: fixed;
                top: 0;
                left: 0;
                width: 38px;
                height: 38px;
                margin-left: -19px;
                margin-top: -19px;
                border-radius: 50%;
                pointer-events: none;
                z-index: 999991;
                opacity: 0;
                border: 1.5px solid rgba(59, 130, 246, 0.62);
                background: radial-gradient(circle, rgba(96, 165, 250, 0.16) 0%, rgba(34, 211, 238, 0.05) 65%, transparent 100%);
                box-shadow:
                    0 0 18px rgba(59, 130, 246, 0.34),
                    inset 0 0 8px rgba(255, 255, 255, 0.55);
                will-change: transform, width, height, opacity;
                transition: width 180ms ease, height 180ms ease, margin 180ms ease,
                            border-color 180ms ease, box-shadow 180ms ease, opacity 220ms ease;
            }
            .gfx-ring.is-hover {
                width: 54px;
                height: 54px;
                margin-left: -27px;
                margin-top: -27px;
                border-color: rgba(79, 70, 229, 0.78);
                box-shadow:
                    0 0 28px rgba(59, 130, 246, 0.48),
                    0 0 12px rgba(34, 211, 238, 0.35),
                    inset 0 0 12px rgba(255, 255, 255, 0.72);
            }
            .gfx-ring.is-down {
                width: 28px;
                height: 28px;
                margin-left: -14px;
                margin-top: -14px;
                border-color: rgba(6, 182, 212, 0.92);
            }
            .gfx-core {
                position: fixed;
                top: 0;
                left: 0;
                width: 10px;
                height: 10px;
                margin-left: -5px;
                margin-top: -5px;
                border-radius: 50%;
                pointer-events: none;
                z-index: 999992;
                opacity: 0;
                background: radial-gradient(circle, #FFFFFF 0%, #60A5FA 55%, rgba(37, 99, 235, 0) 100%);
                box-shadow:
                    0 0 12px rgba(59, 130, 246, 0.85),
                    0 0 24px rgba(34, 211, 238, 0.55);
                will-change: transform, opacity;
                transition: opacity 200ms ease;
            }
            .gfx-ripple {
                position: fixed;
                width: 14px;
                height: 14px;
                margin-left: -7px;
                margin-top: -7px;
                border-radius: 50%;
                pointer-events: none;
                z-index: 999991;
                border: 2px solid rgba(59, 130, 246, 0.75);
                box-shadow: 0 0 18px rgba(34, 211, 238, 0.55);
                animation: gfx-ripple-out 520ms cubic-bezier(0.22, 1, 0.36, 1) forwards;
            }
            @keyframes gfx-ripple-out {
                0% { transform: scale(0.8); opacity: 0.9; }
                100% { transform: scale(5.2); opacity: 0; }
            }
        `;
        document.head.appendChild(style);
    }

    const spotlight = document.createElement('div');
    spotlight.className = 'gfx-spotlight';
    const canvas = document.createElement('canvas');
    canvas.className = 'gfx-canvas';
    const ring = document.createElement('div');
    ring.className = 'gfx-ring';
    const core = document.createElement('div');
    core.className = 'gfx-core';

    document.body.appendChild(spotlight);
    document.body.appendChild(canvas);
    document.body.appendChild(ring);
    document.body.appendChild(core);

    const ctx = canvas.getContext('2d');
    let dpr = Math.min(window.devicePixelRatio || 1, 2);

    function resize() {
        dpr = Math.min(window.devicePixelRatio || 1, 2);
        canvas.width = Math.floor(window.innerWidth * dpr);
        canvas.height = Math.floor(window.innerHeight * dpr);
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    }
    resize();

    const INTERACTIVE_SEL = 'a, button, [role="tab"], input, textarea, select, label, .glass-result-card, .glass-metric-tile, .glass-module-card';
    const CARD_SEL = '.glass-hero, .glass-result-card, .glass-metric-tile, .glass-module-card, [data-testid="stVerticalBlockBorderWrapper"]';

    const state = {
        active: false,
        tx: -500,
        ty: -500,
        rx: -500,
        ry: -500,
        cx: -500,
        cy: -500,
        raf: 0,
        trail: [],
        sparks: [],
        lastSparkX: -500,
        lastSparkY: -500,
        hoveredCard: null,
    };

    function spawnSparks(x, y, vx, vy) {
        if (state.sparks.length > 42) return;
        const hues = ['rgba(59,130,246,', 'rgba(6,182,212,', 'rgba(139,92,246,'];
        const color = hues[Math.floor(Math.random() * hues.length)];
        state.sparks.push({
            x: x + (Math.random() - 0.5) * 6,
            y: y + (Math.random() - 0.5) * 6,
            vx: -vx * 0.08 + (Math.random() - 0.5) * 0.9,
            vy: -vy * 0.08 + (Math.random() - 0.5) * 0.9 - 0.15,
            r: 1.4 + Math.random() * 2.2,
            life: 1,
            decay: 0.032 + Math.random() * 0.025,
            color,
        });
    }

    function updateCardSheen(target, x, y) {
        const card = target && target.closest ? target.closest(CARD_SEL) : null;
        if (state.hoveredCard && state.hoveredCard !== card) {
            state.hoveredCard.style.removeProperty('--card-mx');
            state.hoveredCard.style.removeProperty('--card-my');
            state.hoveredCard.classList.remove('gfx-card-lit');
        }
        state.hoveredCard = card;
        if (card) {
            const rect = card.getBoundingClientRect();
            card.style.setProperty('--card-mx', (x - rect.left).toFixed(1) + 'px');
            card.style.setProperty('--card-my', (y - rect.top).toFixed(1) + 'px');
            card.classList.add('gfx-card-lit');
        }
    }

    function startLoop() {
        if (state.raf) return;
        state.raf = window.requestAnimationFrame(tick);
    }

    function tick() {
        state.raf = 0;

        // Smooth spring interpolation
        state.cx += (state.tx - state.cx) * 0.42;
        state.cy += (state.ty - state.cy) * 0.42;
        state.rx += (state.tx - state.rx) * 0.15;
        state.ry += (state.ty - state.ry) * 0.15;

        core.style.transform = `translate3d(${state.cx.toFixed(1)}px, ${state.cy.toFixed(1)}px, 0)`;
        ring.style.transform = `translate3d(${state.rx.toFixed(1)}px, ${state.ry.toFixed(1)}px, 0)`;
        spotlight.style.setProperty('--gfx-x', `${state.rx.toFixed(1)}px`);
        spotlight.style.setProperty('--gfx-y', `${state.ry.toFixed(1)}px`);

        // Render silky glowing comet trail + stardust motes
        ctx.clearRect(0, 0, window.innerWidth, window.innerHeight);

        const trail = state.trail;
        for (let i = trail.length - 1; i >= 0; i--) {
            trail[i].life -= 0.065;
            if (trail[i].life <= 0) trail.splice(i, 1);
        }

        if (trail.length > 1) {
            for (let i = 1; i < trail.length; i++) {
                const p0 = trail[i - 1];
                const p1 = trail[i];
                const alpha = Math.max(0, p1.life * 0.52);
                const width = Math.max(1, p1.life * 7.5);
                ctx.beginPath();
                ctx.moveTo(p0.x, p0.y);
                ctx.lineTo(p1.x, p1.y);
                ctx.strokeStyle = `rgba(59, 130, 246, ${alpha.toFixed(3)})`;
                ctx.lineWidth = width;
                ctx.lineCap = 'round';
                ctx.shadowBlur = 14;
                ctx.shadowColor = 'rgba(34, 211, 238, 0.75)';
                ctx.stroke();
            }
            ctx.shadowBlur = 0;
        }

        const sparks = state.sparks;
        for (let i = sparks.length - 1; i >= 0; i--) {
            const s = sparks[i];
            s.x += s.vx;
            s.y += s.vy;
            s.life -= s.decay;
            if (s.life <= 0) {
                sparks.splice(i, 1);
                continue;
            }
            ctx.beginPath();
            ctx.arc(s.x, s.y, s.r * s.life, 0, Math.PI * 2);
            ctx.fillStyle = `${s.color}${(s.life * 0.78).toFixed(3)})`;
            ctx.fill();
        }

        const dist = Math.hypot(state.tx - state.rx, state.ty - state.ry);
        if (dist > 0.35 || trail.length > 0 || sparks.length > 0) {
            state.raf = window.requestAnimationFrame(tick);
        }
    }

    window.addEventListener('resize', resize, { passive: true });

    window.addEventListener('pointermove', (e) => {
        if (e.pointerType === 'touch') return;
        const x = e.clientX;
        const y = e.clientY;
        if (!state.active) {
            state.active = true;
            state.cx = state.rx = state.tx = x;
            state.cy = state.ry = state.ty = y;
            spotlight.style.opacity = '1';
            ring.style.opacity = '1';
            core.style.opacity = '1';
        }
        const vx = x - state.tx;
        const vy = y - state.ty;
        state.tx = x;
        state.ty = y;

        state.trail.push({ x, y, life: 1 });
        if (state.trail.length > 18) state.trail.shift();

        if (Math.hypot(x - state.lastSparkX, y - state.lastSparkY) > 14) {
            state.lastSparkX = x;
            state.lastSparkY = y;
            spawnSparks(x, y, vx, vy);
        }

        const isInteractive = !!(e.target && e.target.closest && e.target.closest(INTERACTIVE_SEL));
        ring.classList.toggle('is-hover', isInteractive);
        updateCardSheen(e.target, x, y);
        startLoop();
    }, { passive: true });

    window.addEventListener('pointerdown', (e) => {
        if (e.pointerType === 'touch') return;
        ring.classList.add('is-down');
        const rip = document.createElement('div');
        rip.className = 'gfx-ripple';
        rip.style.left = `${e.clientX}px`;
        rip.style.top = `${e.clientY}px`;
        document.body.appendChild(rip);
        rip.addEventListener('animationend', () => rip.remove(), { once: true });
    }, { passive: true });

    window.addEventListener('pointerup', () => {
        ring.classList.remove('is-down');
    }, { passive: true });

    document.addEventListener('mouseleave', () => {
        state.active = false;
        spotlight.style.opacity = '0';
        ring.style.opacity = '0';
        core.style.opacity = '0';
        updateCardSheen(null, -500, -500);
    });

    window.__glassCursorFX = true;
}
"""

_cursor_fx_component = st.components.v2.component(
    "glassify_cursor_fx",
    js=_CURSOR_FX_JS,
    isolate_styles=False,
)


def mount_cursor_fx() -> None:
    """Mount global glowing cursor & glass spotlight FX once per page."""
    _cursor_fx_component(key="glassify_cursor_fx_root", height=1)
