import React, { useEffect, useRef, useState } from 'react';

const RULER_CSS_HEIGHT = 22;
const TICK_STEPS = [0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 15, 30, 60, 120, 300];

function formatRulerTime(sec, step) {
  const safe = Math.max(0, sec);
  const mins = Math.floor(safe / 60);
  const rem = safe - mins * 60;
  if (step < 1) {
    const decimals = step < 0.1 ? 2 : 1;
    const remStr = rem.toFixed(decimals).padStart(3 + decimals, '0');
    return `${mins}:${remStr}`;
  }
  const whole = Math.floor(rem + 1e-6);
  return `${mins}:${String(whole).padStart(2, '0')}`;
}

export default function WaveformCanvas({
  originalPeaks,
  patchedPeaks,
  activeTrack,
  currentTime,
  contextWindow,
  editWindow,
  pauses,
  zoom,
  viewStartSec = 0,
  trimStartMs = 0,
  trimEndMs = 0,
  onSeek,
  onTrimEdges,
  onZoomChange,
  onViewStartChange,
}) {
  const wrapRef = useRef(null);
  const canvasRef = useRef(null);
  const scrollTrackRef = useRef(null);
  const dragRef = useRef(null);
  const scrollDragRef = useRef(null);

  const [hoverHandle, setHoverHandle] = useState(null);
  const [dragPreview, setDragPreview] = useState(null);
  const [scrollDragging, setScrollDragging] = useState(false);
  const [canvasSize, setCanvasSize] = useState({ width: 0, height: 0, dpr: 1 });
  const [themeTick, setThemeTick] = useState(0);

  const duration = originalPeaks?.duration_sec || 0;
  const effectiveZoom = Math.max(1, zoom || 1);
  const viewDuration = duration > 0 ? duration / effectiveZoom : 0;
  const maxViewStart = Math.max(0, duration - viewDuration);
  const viewStart = Math.max(0, Math.min(maxViewStart, viewStartSec));
  const viewEnd = viewStart + viewDuration;

  // Observe container resize so the backing bitmap always matches exact device pixels.
  useEffect(() => {
    const el = wrapRef.current;
    if (!el) return;
    const updateSize = () => {
      const rect = canvasRef.current?.getBoundingClientRect() || el.getBoundingClientRect();
      const dpr = window.devicePixelRatio || 1;
      const width = Math.max(300, Math.floor(rect.width * dpr));
      const height = Math.max(140, Math.floor(rect.height * dpr));
      setCanvasSize((prev) =>
        prev.width === width && prev.height === height && prev.dpr === dpr
          ? prev
          : { width, height, dpr },
      );
    };
    updateSize();
    if (typeof ResizeObserver !== 'undefined') {
      const ro = new ResizeObserver(updateSize);
      ro.observe(el);
      return () => ro.disconnect();
    }
    window.addEventListener('resize', updateSize);
    return () => window.removeEventListener('resize', updateSize);
  }, []);

  // Re-render canvas whenever system light/dark color scheme switches.
  useEffect(() => {
    const mql = window.matchMedia?.('(prefers-color-scheme: dark)');
    if (!mql) return undefined;
    const onChange = () => setThemeTick((t) => t + 1);
    mql.addEventListener('change', onChange);
    return () => mql.removeEventListener('change', onChange);
  }, []);

  // Native non-passive wheel listener for smooth pointer-centered zoom & Shift+wheel horizontal pan.
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return undefined;
    const onWheel = (e) => {
      if (!duration || viewDuration <= 0) return;
      if (e.shiftKey || Math.abs(e.deltaX) > Math.abs(e.deltaY)) {
        if (!onViewStartChange || effectiveZoom <= 1) return;
        e.preventDefault();
        const delta = e.shiftKey && Math.abs(e.deltaY) >= Math.abs(e.deltaX) ? e.deltaY : e.deltaX;
        const panSec = (delta / 500) * viewDuration;
        onViewStartChange(Math.max(0, Math.min(maxViewStart, viewStart + panSec)));
        return;
      }
      if (!onZoomChange || !onViewStartChange || e.deltaY === 0) return;
      e.preventDefault();
      const rect = canvas.getBoundingClientRect();
      const ratio = rect.width > 0 ? Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width)) : 0.5;
      const anchorSec = viewStart + ratio * viewDuration;
      const factor = e.deltaY < 0 ? 1.3 : 1 / 1.3;
      let nextZoom = Math.max(1, Math.min(64, effectiveZoom * factor));
      nextZoom = nextZoom < 1.06 ? 1 : Math.round(nextZoom * 10) / 10;
      const nextViewDur = duration / nextZoom;
      const nextStart = Math.max(0, Math.min(duration - nextViewDur, anchorSec - ratio * nextViewDur));
      onZoomChange(nextZoom);
      onViewStartChange(nextStart);
    };
    canvas.addEventListener('wheel', onWheel, { passive: false });
    return () => canvas.removeEventListener('wheel', onWheel);
  }, [duration, viewDuration, effectiveZoom, viewStart, maxViewStart, onZoomChange, onViewStartChange]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const dpr = canvasSize.dpr || window.devicePixelRatio || 1;
    const rect = canvas.getBoundingClientRect();
    const width = canvasSize.width || Math.max(300, Math.floor(rect.width * dpr));
    const height = canvasSize.height || Math.max(140, Math.floor(rect.height * dpr));
    if (canvas.width !== width || canvas.height !== height) {
      canvas.width = width;
      canvas.height = height;
    }

    const cs = getComputedStyle(canvas);
    const tok = (name, fallback) => cs.getPropertyValue(name).trim() || fallback;
    const colors = {
      bg: tok('--canvas-bg', '#070a10'),
      rulerBg: tok('--canvas-ruler-bg', 'rgba(15, 23, 42, 0.65)'),
      rulerLine: tok('--canvas-ruler-line', 'rgba(148, 163, 184, 0.22)'),
      rulerText: tok('--canvas-ruler-text', '#94a3b8'),
      grid: tok('--canvas-grid', 'rgba(148, 163, 184, 0.2)'),
      waveA: tok('--canvas-wave-a', '#38bdf8'),
      waveB: tok('--canvas-wave-b', '#22c55e'),
      playhead: tok('--canvas-playhead', '#f8fafc'),
      emptyText: tok('--canvas-empty-text', '#8394ad'),
      handle: tok('--canvas-handle', '#4ade80'),
      handlePreview: tok('--canvas-handle-preview', '#fbbf24'),
      pause: tok('--canvas-pause', 'rgba(148, 163, 184, 0.35)'),
      badgeBg: tok('--canvas-badge-bg', '#0f172a'),
      badgeFg: tok('--canvas-badge-fg', '#f8fafc'),
    };

    const ctx = canvas.getContext('2d');
    ctx.clearRect(0, 0, width, height);
    ctx.fillStyle = colors.bg;
    ctx.fillRect(0, 0, width, height);

    if (!originalPeaks || !originalPeaks.mins || originalPeaks.mins.length === 0 || viewDuration <= 0) {
      ctx.fillStyle = colors.emptyText;
      ctx.font = `${14 * dpr}px sans-serif`;
      ctx.fillText('Load a .wav, .mp3, .flac, .mp4, or .mkv file to view waveform', 20 * dpr, height / 2);
      return;
    }

    const rulerH = Math.round(RULER_CSS_HEIGHT * dpr);
    const waveTop = rulerH;
    const waveH = Math.max(60, height - waveTop);
    const midY = waveTop + waveH / 2;
    const toX = (sec) => ((sec - viewStart) / viewDuration) * width;

    // 1. Subtle Time Ruler along top
    ctx.fillStyle = colors.rulerBg;
    ctx.fillRect(0, 0, width, rulerH);
    ctx.strokeStyle = colors.rulerLine;
    ctx.lineWidth = 1 * dpr;
    ctx.beginPath();
    ctx.moveTo(0, rulerH);
    ctx.lineTo(width, rulerH);
    ctx.stroke();

    const minTickPx = 76 * dpr;
    const step =
      TICK_STEPS.find((s) => (s / viewDuration) * width >= minTickPx) ||
      TICK_STEPS[TICK_STEPS.length - 1];
    const firstTick = Math.ceil(viewStart / step) * step;
    ctx.fillStyle = colors.rulerText;
    ctx.font = `${10.5 * dpr}px ui-monospace, Consolas, monospace`;
    ctx.textBaseline = 'middle';
    let lastLabelEndX = -Infinity;
    for (let t = firstTick; t <= viewEnd + step * 0.01; t += step) {
      const tx = toX(t);
      if (tx < -2 || tx > width + 2) continue;
      ctx.strokeStyle = colors.rulerLine;
      ctx.beginPath();
      ctx.moveTo(tx, rulerH - 6 * dpr);
      ctx.lineTo(tx, rulerH);
      ctx.stroke();
      const label = formatRulerTime(t, step);
      const labelW = ctx.measureText(label).width;
      const labelX = tx + 4 * dpr;
      if (labelX >= lastLabelEndX + 8 * dpr && labelX + labelW <= width - 4 * dpr) {
        ctx.fillText(label, labelX, rulerH * 0.48);
        lastLabelEndX = labelX + labelW;
      }
    }

    // 2. Highlight <=24s context window & selected word span
    if (contextWindow) {
      const cx1 = toX(contextWindow.slice_start);
      const cx2 = toX(contextWindow.slice_end);
      ctx.fillStyle = 'rgba(56, 189, 248, 0.12)';
      ctx.fillRect(cx1, waveTop, Math.max(2, cx2 - cx1), waveH);

      const sx1 = toX(contextWindow.span_start);
      const sx2 = toX(contextWindow.span_end);
      ctx.fillStyle = 'rgba(245, 158, 11, 0.24)';
      ctx.fillRect(sx1, waveTop, Math.max(2, sx2 - sx1), waveH);
    }

    // 3. Highlight active patched splice region & trim handles (+ live drag preview)
    if (editWindow) {
      const ex1 = toX(editWindow.startSec);
      const ex2 = toX(editWindow.endSec);
      ctx.fillStyle = 'rgba(34, 197, 94, 0.16)';
      ctx.fillRect(ex1, waveTop, Math.max(2, ex2 - ex1), waveH);

      const drawHandle = (xPos, color, alpha = 1) => {
        ctx.save();
        ctx.globalAlpha = alpha;
        ctx.fillStyle = color;
        ctx.fillRect(xPos - 1.5 * dpr, waveTop, 3 * dpr, waveH);
        ctx.fillRect(xPos - 5 * dpr, waveTop, 10 * dpr, 12 * dpr);
        ctx.restore();
      };

      drawHandle(ex1, colors.handle, dragPreview?.which === 'start' ? 0.45 : 1);
      drawHandle(ex2, colors.handle, dragPreview?.which === 'end' ? 0.45 : 1);

      if (dragPreview) {
        const pxEdge = toX(dragPreview.previewSec);
        const spanA = dragPreview.which === 'start' ? pxEdge : ex1;
        const spanB = dragPreview.which === 'end' ? pxEdge : ex2;
        ctx.fillStyle = 'rgba(251, 191, 36, 0.14)';
        ctx.fillRect(Math.min(spanA, spanB), waveTop, Math.max(2, Math.abs(spanB - spanA)), waveH);

        drawHandle(pxEdge, colors.handlePreview, 1);

        const sign = dragPreview.deltaMs >= 0 ? '+' : '';
        const badgeText = `[ ${sign}${dragPreview.deltaMs}ms ]`;
        ctx.font = `700 ${11 * dpr}px ui-monospace, Consolas, monospace`;
        const textW = ctx.measureText(badgeText).width;
        const padX = 7 * dpr;
        const badgeW = textW + padX * 2;
        const badgeH = 20 * dpr;
        const badgeX = Math.max(4 * dpr, Math.min(width - badgeW - 4 * dpr, pxEdge + 8 * dpr));
        const badgeY = waveTop + 8 * dpr;
        ctx.fillStyle = colors.badgeBg;
        ctx.fillRect(badgeX, badgeY, badgeW, badgeH);
        ctx.strokeStyle = colors.handlePreview;
        ctx.lineWidth = 1.5 * dpr;
        ctx.strokeRect(badgeX, badgeY, badgeW, badgeH);
        ctx.fillStyle = colors.badgeFg;
        ctx.textBaseline = 'middle';
        ctx.fillText(badgeText, badgeX + padX, badgeY + badgeH / 2);
      }
    }

    // 4. Pause markers along bottom
    if (pauses && pauses.length) {
      ctx.fillStyle = colors.pause;
      for (const p of pauses) {
        if (p.end < viewStart || p.start > viewEnd) continue;
        const px = toX(p.center);
        ctx.fillRect(px - 1, height - 10 * dpr, 2, 10 * dpr);
      }
    }

    // 5. Center axis line
    ctx.strokeStyle = colors.grid;
    ctx.lineWidth = 1 * dpr;
    ctx.beginPath();
    ctx.moveTo(0, midY);
    ctx.lineTo(width, midY);
    ctx.stroke();

    // 6. Render waveform bars
    const drawWave = (peaks, color, alpha = 1.0) => {
      if (!peaks?.mins?.length) return;
      const n = peaks.mins.length;
      const startBucket = Math.max(0, Math.floor((viewStart / duration) * n));
      const endBucket = Math.min(n - 1, Math.ceil((viewEnd / duration) * n));
      ctx.save();
      ctx.globalAlpha = alpha;
      ctx.fillStyle = color;
      const barStep = Math.max(1, Math.floor((endBucket - startBucket) / (width / (1.5 * dpr))));
      const amp = waveH * 0.44;
      for (let i = startBucket; i <= endBucket; i += barStep) {
        const t = (i / n) * duration;
        const x = toX(t);
        const minV = peaks.mins[i];
        const maxV = peaks.maxs[i];
        const yTop = midY - maxV * amp;
        const yBot = midY - minV * amp;
        const h = Math.max(1.5 * dpr, yBot - yTop);
        ctx.fillRect(x, yTop, Math.max(1.5 * dpr, (width / (endBucket - startBucket + 1)) * barStep), h);
      }
      ctx.restore();
    };

    if (activeTrack === 'B' && patchedPeaks) {
      drawWave(originalPeaks, colors.waveA, 0.25);
      drawWave(patchedPeaks, colors.waveB, 0.92);
    } else {
      drawWave(originalPeaks, colors.waveA, 0.9);
    }

    // 7. Playhead needle + top cap
    if (currentTime >= viewStart && currentTime <= viewEnd) {
      const px = toX(currentTime);
      ctx.strokeStyle = colors.playhead;
      ctx.lineWidth = 2 * dpr;
      ctx.beginPath();
      ctx.moveTo(px, 0);
      ctx.lineTo(px, height);
      ctx.stroke();

      ctx.fillStyle = colors.playhead;
      ctx.beginPath();
      ctx.moveTo(px - 5 * dpr, 0);
      ctx.lineTo(px + 5 * dpr, 0);
      ctx.lineTo(px, 7 * dpr);
      ctx.closePath();
      ctx.fill();
    }
  }, [
    originalPeaks,
    patchedPeaks,
    activeTrack,
    currentTime,
    contextWindow,
    editWindow,
    pauses,
    effectiveZoom,
    duration,
    viewStart,
    viewEnd,
    viewDuration,
    dragPreview,
    canvasSize,
    themeTick,
  ]);

  const secForClientX = (clientX) => {
    const rect = canvasRef.current.getBoundingClientRect();
    const ratio = Math.max(0, Math.min(1, (clientX - rect.left) / rect.width));
    return viewStart + ratio * viewDuration;
  };

  const detectEdgeHandle = (clientX) => {
    if (!editWindow || !canvasRef.current || viewDuration <= 0) return null;
    const rect = canvasRef.current.getBoundingClientRect();
    const x = clientX - rect.left;
    const x1 = ((editWindow.startSec - viewStart) / viewDuration) * rect.width;
    const x2 = ((editWindow.endSec - viewStart) / viewDuration) * rect.width;
    if (Math.abs(x - x1) <= 10) return 'start';
    if (Math.abs(x - x2) <= 10) return 'end';
    return null;
  };

  const computeDragDeltaMs = (clientX, drag) => {
    if (!canvasRef.current) return 0;
    const rect = canvasRef.current.getBoundingClientRect();
    if (rect.width <= 0) return 0;
    const deltaSec = ((clientX - drag.originX) / rect.width) * viewDuration;
    const rawDeltaMs = Math.round(deltaSec * 1000);
    const currentOffset = drag.handle === 'start' ? trimStartMs : trimEndMs;
    const clampedTotal = Math.max(-80, Math.min(80, currentOffset + rawDeltaMs));
    return clampedTotal - currentOffset;
  };

  const handlePointerDown = (e) => {
    if (!duration || viewDuration <= 0 || !canvasRef.current) return;
    const handle = detectEdgeHandle(e.clientX);
    if (handle && onTrimEdges) {
      const baseSec = handle === 'start' ? editWindow.startSec : editWindow.endSec;
      dragRef.current = { handle, originX: e.clientX, baseSec };
      setDragPreview({ which: handle, deltaMs: 0, previewSec: baseSec });
      canvasRef.current.setPointerCapture(e.pointerId);
      return;
    }
    onSeek(secForClientX(e.clientX));
  };

  const handlePointerMove = (e) => {
    if (!dragRef.current) {
      setHoverHandle(detectEdgeHandle(e.clientX));
      return;
    }
    const deltaMs = computeDragDeltaMs(e.clientX, dragRef.current);
    setDragPreview({
      which: dragRef.current.handle,
      deltaMs,
      previewSec: dragRef.current.baseSec + deltaMs / 1000,
    });
  };

  const clearDrag = (e) => {
    if (canvasRef.current && e?.pointerId !== undefined) {
      try {
        if (canvasRef.current.hasPointerCapture(e.pointerId)) {
          canvasRef.current.releasePointerCapture(e.pointerId);
        }
      } catch {
        // ignore capture release error
      }
    }
    dragRef.current = null;
    setDragPreview(null);
  };

  const handlePointerUp = (e) => {
    if (!dragRef.current || !onTrimEdges || !canvasRef.current) return;
    const deltaMs = computeDragDeltaMs(e.clientX, dragRef.current);
    const which = dragRef.current.handle;
    clearDrag(e);
    if (Math.abs(deltaMs) >= 2) {
      onTrimEdges(which, deltaMs);
    }
  };

  const thumbWidthPct = duration > 0 ? Math.max(4, Math.min(100, (viewDuration / duration) * 100)) : 100;
  const thumbLeftPct = maxViewStart > 0 ? (viewStart / maxViewStart) * (100 - thumbWidthPct) : 0;

  const handleScrollbarPointerDown = (e) => {
    if (!scrollTrackRef.current || !onViewStartChange || maxViewStart <= 0) return;
    const rect = scrollTrackRef.current.getBoundingClientRect();
    const clickRatio = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
    const isThumb = e.target.dataset?.thumb === 'true';
    if (!isThumb) {
      const targetCenter = clickRatio * duration;
      onViewStartChange(Math.max(0, Math.min(maxViewStart, targetCenter - viewDuration / 2)));
    }
    scrollDragRef.current = { originX: e.clientX, originStart: viewStart, trackWidth: rect.width };
    setScrollDragging(true);
    scrollTrackRef.current.setPointerCapture(e.pointerId);
  };

  const handleScrollbarPointerMove = (e) => {
    if (!scrollDragRef.current || !onViewStartChange || maxViewStart <= 0) return;
    const usablePx = Math.max(20, scrollDragRef.current.trackWidth * (1 - thumbWidthPct / 100));
    const dx = e.clientX - scrollDragRef.current.originX;
    const nextStart = scrollDragRef.current.originStart + (dx / usablePx) * maxViewStart;
    onViewStartChange(Math.max(0, Math.min(maxViewStart, nextStart)));
  };

  const handleScrollbarPointerUp = (e) => {
    if (!scrollDragRef.current) return;
    scrollDragRef.current = null;
    setScrollDragging(false);
    if (scrollTrackRef.current?.hasPointerCapture(e.pointerId)) {
      scrollTrackRef.current.releasePointerCapture(e.pointerId);
    }
  };

  return (
    <div>
      <div ref={wrapRef} className="waveform-wrap">
        <canvas
          ref={canvasRef}
          className="waveform-canvas"
          style={{ cursor: dragPreview || hoverHandle ? 'ew-resize' : 'crosshair' }}
          onPointerDown={handlePointerDown}
          onPointerMove={handlePointerMove}
          onPointerUp={handlePointerUp}
          onPointerCancel={clearDrag}
          aria-label="Audio waveform timeline. Click to seek, scroll wheel to zoom, Shift+scroll to pan, or drag green splice edges to fine-trim."
        />
      </div>

      {effectiveZoom > 1 && duration > 0 && (
        <div
          ref={scrollTrackRef}
          className="waveform-scrollbar"
          role="scrollbar"
          tabIndex={0}
          aria-label="Pan zoomed waveform timeline"
          aria-valuemin={0}
          aria-valuemax={Math.round(maxViewStart * 100) / 100}
          aria-valuenow={Math.round(viewStart * 100) / 100}
          onPointerDown={handleScrollbarPointerDown}
          onPointerMove={handleScrollbarPointerMove}
          onPointerUp={handleScrollbarPointerUp}
          onPointerCancel={handleScrollbarPointerUp}
          onKeyDown={(e) => {
            if (!onViewStartChange) return;
            const step = viewDuration * 0.15;
            if (e.key === 'ArrowLeft') {
              e.preventDefault();
              onViewStartChange(Math.max(0, viewStart - step));
            } else if (e.key === 'ArrowRight') {
              e.preventDefault();
              onViewStartChange(Math.min(maxViewStart, viewStart + step));
            } else if (e.key === 'Home') {
              e.preventDefault();
              onViewStartChange(0);
            } else if (e.key === 'End') {
              e.preventDefault();
              onViewStartChange(maxViewStart);
            }
          }}
        >
          <div
            data-thumb="true"
            className={`waveform-scroll-thumb ${scrollDragging ? 'dragging' : ''}`}
            style={{
              left: `${thumbLeftPct}%`,
              width: `${thumbWidthPct}%`,
            }}
          />
        </div>
      )}
    </div>
  );
}
