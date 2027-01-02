import React, { useEffect, useMemo, useRef, useState } from 'react';

const RULER_CSS_HEIGHT = 22;
const TICK_STEPS = [0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 15, 30, 60, 120, 300];

// Obsidian silence -> deep steel -> studio teal -> signal terracotta -> warm amber -> ivory
const SPEC_STOPS = [
  [0.0, 12, 12, 13],
  [0.14, 12, 46, 74],
  [0.28, 14, 116, 144],
  [0.48, 159, 50, 22],
  [0.66, 217, 78, 42],
  [0.82, 234, 138, 28],
  [0.93, 251, 191, 36],
  [1.0, 254, 243, 199],
];

const SPEC_LUT = (() => {
  const lut = new Uint8ClampedArray(256 * 3);
  for (let i = 0; i < 256; i += 1) {
    const t = i / 255;
    let sIdx = 0;
    while (sIdx < SPEC_STOPS.length - 2 && t > SPEC_STOPS[sIdx + 1][0]) {
      sIdx += 1;
    }
    const [t0, r0, g0, b0] = SPEC_STOPS[sIdx];
    const [t1, r1, g1, b1] = SPEC_STOPS[sIdx + 1];
    const span = Math.max(1e-6, t1 - t0);
    const u = Math.max(0, Math.min(1, (t - t0) / span));
    lut[i * 3] = Math.round(r0 + (r1 - r0) * u);
    lut[i * 3 + 1] = Math.round(g0 + (g1 - g0) * u);
    lut[i * 3 + 2] = Math.round(b0 + (b1 - b0) * u);
  }
  return lut;
})();

function formatFreqKhz(hz) {
  const khz = hz / 1000;
  return Math.abs(khz - Math.round(khz)) < 0.05 ? `${Math.round(khz)} kHz` : `${khz.toFixed(1)} kHz`;
}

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
  waveViewMode = 'wave',
  spectrogram = null,
  spectrogramLoading = false,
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

  const decodedSpec = useMemo(() => {
    if (!spectrogram?.data_b64 || !spectrogram.cols || !spectrogram.bins) return null;
    try {
      const binStr = atob(spectrogram.data_b64);
      const bytes = new Uint8Array(binStr.length);
      for (let i = 0; i < binStr.length; i += 1) {
        bytes[i] = binStr.charCodeAt(i);
      }
      const cols = spectrogram.cols;
      const bins = spectrogram.bins;
      const offscreen = document.createElement('canvas');
      offscreen.width = cols;
      offscreen.height = bins;
      const offCtx = offscreen.getContext('2d');
      if (!offCtx) return null;
      const img = offCtx.createImageData(cols, bins);
      const rgba = img.data;
      for (let col = 0; col < cols; col += 1) {
        const colBase = col * bins;
        for (let row = 0; row < bins; row += 1) {
          const bin = bins - 1 - row;
          const idx = colBase + bin;
          const v = idx < bytes.length ? bytes[idx] : 0;
          const lutIdx = v * 3;
          const p = (row * cols + col) * 4;
          rgba[p] = SPEC_LUT[lutIdx];
          rgba[p + 1] = SPEC_LUT[lutIdx + 1];
          rgba[p + 2] = SPEC_LUT[lutIdx + 2];
          rgba[p + 3] = 255;
        }
      }
      offCtx.putImageData(img, 0, 0);
      const startSec = Number.isFinite(spectrogram.start_sec) ? spectrogram.start_sec : 0;
      const endSec = Number.isFinite(spectrogram.end_sec)
        ? spectrogram.end_sec
        : startSec + (spectrogram.duration_sec || 0);
      return {
        canvas: offscreen,
        cols,
        bins,
        startSec,
        endSec,
        durationSec: Math.max(0, endSec - startSec),
        nyquistHz: spectrogram.nyquist_hz || (spectrogram.sample_rate ? spectrogram.sample_rate / 2 : 24000),
      };
    } catch {
      return null;
    }
  }, [spectrogram]);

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

  // Re-render canvas whenever system light/dark color scheme or data-theme attribute switches.
  useEffect(() => {
    const onThemeChange = () => setThemeTick((t) => t + 1);
    const mql = window.matchMedia?.('(prefers-color-scheme: dark)');
    mql?.addEventListener('change', onThemeChange);
    let mo = null;
    if (typeof MutationObserver !== 'undefined') {
      mo = new MutationObserver(onThemeChange);
      mo.observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });
    }
    return () => {
      mql?.removeEventListener('change', onThemeChange);
      mo?.disconnect();
    };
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
      bg: tok('--canvas-bg', '#0c0c0d'),
      rulerBg: tok('--canvas-ruler-bg', '#131315'),
      rulerLine: tok('--canvas-ruler-line', 'rgba(255, 255, 255, 0.10)'),
      rulerText: tok('--canvas-ruler-text', '#a1a1aa'),
      grid: tok('--canvas-grid', 'rgba(255, 255, 255, 0.09)'),
      waveA: tok('--canvas-wave-a', '#60a5fa'),
      waveB: tok('--canvas-wave-b', '#34d399'),
      playhead: tok('--canvas-playhead', '#f06a43'),
      emptyText: tok('--canvas-empty-text', '#7c7c86'),
      handle: tok('--canvas-handle', '#34d399'),
      handlePreview: tok('--canvas-handle-preview', '#fbbf24'),
      pause: tok('--canvas-pause', 'rgba(161, 161, 170, 0.35)'),
      badgeBg: tok('--canvas-badge-bg', '#1a1a1d'),
      badgeFg: tok('--canvas-badge-fg', '#f4f4f6'),
      contextFill: tok('--canvas-context-fill', 'rgba(96, 165, 250, 0.10)'),
      spanFill: tok('--canvas-span-fill', 'rgba(251, 191, 36, 0.18)'),
      editFill: tok('--canvas-edit-fill', 'rgba(52, 211, 153, 0.14)'),
      dragFill: tok('--canvas-drag-fill', 'rgba(251, 191, 36, 0.14)'),
      specBg: tok('--canvas-spec-bg', '#0c0c0d'),
      specGrid: tok('--canvas-spec-grid', 'rgba(244, 244, 246, 0.16)'),
      specAir: tok('--canvas-spec-air', 'rgba(240, 106, 67, 0.52)'),
      specAirText: tok('--canvas-spec-air-text', '#ffb39b'),
      specWaveA: tok('--canvas-spec-wave-a', '#60a5fa'),
      specWaveB: tok('--canvas-spec-wave-b', '#34d399'),
      specPlayhead: tok('--canvas-spec-playhead', '#f4f4f6'),
      specPlayheadShadow: tok('--canvas-spec-playhead-shadow', 'rgba(12, 12, 13, 0.75)'),
      specLabelBg: tok('--canvas-spec-label-bg', 'rgba(12, 12, 13, 0.80)'),
      specLabelFg: tok('--canvas-spec-label-fg', '#f4f4f6'),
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
    const showSpec = waveViewMode !== 'wave';
    const showWave = waveViewMode !== 'spec';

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

    // 1b. Studio spectrogram heatmap backdrop + frequency grid lines (Mix / Spec modes)
    const nyquistHz = decodedSpec?.nyquistHz || (originalPeaks?.sample_rate ? originalPeaks.sample_rate / 2 : 24000);
    const freqRefs = [];
    if (showSpec) {
      ctx.fillStyle = colors.specBg;
      ctx.fillRect(0, waveTop, width, waveH);

      if (decodedSpec && decodedSpec.durationSec > 0) {
        const overlapStart = Math.max(viewStart, decodedSpec.startSec);
        const overlapEnd = Math.min(viewEnd, decodedSpec.endSec);
        if (overlapEnd > overlapStart) {
          const sx = ((overlapStart - decodedSpec.startSec) / decodedSpec.durationSec) * decodedSpec.cols;
          const sw = ((overlapEnd - overlapStart) / decodedSpec.durationSec) * decodedSpec.cols;
          const dx = toX(overlapStart);
          const dw = Math.max(1, toX(overlapEnd) - dx);
          ctx.save();
          ctx.beginPath();
          ctx.rect(0, waveTop, width, waveH);
          ctx.clip();
          ctx.globalAlpha = waveViewMode === 'mix' ? 0.55 : 1.0;
          ctx.imageSmoothingEnabled = true;
          ctx.imageSmoothingQuality = 'high';
          ctx.drawImage(decodedSpec.canvas, sx, 0, sw, decodedSpec.bins, dx, waveTop, dw, waveH);
          ctx.restore();
        }
      } else if (spectrogramLoading && waveViewMode === 'spec') {
        ctx.save();
        ctx.fillStyle = colors.specLabelFg;
        ctx.font = `${12 * dpr}px ui-monospace, Consolas, monospace`;
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillText('Generating spectrogram...', width / 2, waveTop + waveH / 2);
        ctx.restore();
      }

      if (4000 < nyquistHz * 0.9) {
        freqRefs.push({ hz: 4000, label: '4 kHz', isAir: false, isNyq: false });
      }
      if (12000 < nyquistHz * 0.9) {
        freqRefs.push({ hz: 12000, label: '12 kHz air', isAir: true, isNyq: false });
      }
      freqRefs.push({ hz: nyquistHz, label: `${formatFreqKhz(nyquistHz)} Nyq`, isAir: false, isNyq: true });

      ctx.save();
      ctx.lineWidth = 1 * dpr;
      for (const ref of freqRefs) {
        const y = ref.isNyq ? waveTop + 0.5 * dpr : waveTop + waveH * (1 - ref.hz / nyquistHz);
        ctx.strokeStyle = ref.isAir ? colors.specAir : colors.specGrid;
        ctx.setLineDash(ref.isAir ? [5 * dpr, 4 * dpr] : []);
        ctx.beginPath();
        ctx.moveTo(0, y);
        ctx.lineTo(width, y);
        ctx.stroke();
      }
      ctx.restore();
    }

    // 2. Highlight <=24s context window & selected word span
    if (contextWindow) {
      const cx1 = toX(contextWindow.slice_start);
      const cx2 = toX(contextWindow.slice_end);
      ctx.fillStyle = colors.contextFill;
      ctx.fillRect(cx1, waveTop, Math.max(2, cx2 - cx1), waveH);

      const sx1 = toX(contextWindow.span_start);
      const sx2 = toX(contextWindow.span_end);
      ctx.fillStyle = colors.spanFill;
      ctx.fillRect(sx1, waveTop, Math.max(2, sx2 - sx1), waveH);
    }

    // 3. Highlight active patched splice region & trim handles (+ live drag preview)
    if (editWindow) {
      const ex1 = toX(editWindow.startSec);
      const ex2 = toX(editWindow.endSec);
      ctx.fillStyle = colors.editFill;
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
        ctx.fillStyle = colors.dragFill;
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

    // 5. Center axis line & 6. Waveform bars (hidden in pure Spec mode)
    if (showWave) {
      ctx.strokeStyle = showSpec ? colors.specGrid : colors.grid;
      ctx.lineWidth = 1 * dpr;
      ctx.beginPath();
      ctx.moveTo(0, midY);
      ctx.lineTo(width, midY);
      ctx.stroke();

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

      const waveA = showSpec ? colors.specWaveA : colors.waveA;
      const waveB = showSpec ? colors.specWaveB : colors.waveB;
      if (activeTrack === 'B' && patchedPeaks) {
        drawWave(originalPeaks, waveA, showSpec ? 0.3 : 0.25);
        drawWave(patchedPeaks, waveB, showSpec ? 0.96 : 0.92);
      } else {
        drawWave(originalPeaks, waveA, showSpec ? 0.95 : 0.9);
      }
    }

    // 6b. Left-margin frequency labels (drawn above spectrogram & waveforms)
    if (showSpec && freqRefs.length > 0) {
      ctx.save();
      ctx.font = `600 ${9.5 * dpr}px ui-monospace, Consolas, monospace`;
      ctx.textBaseline = 'middle';
      const padX = 4 * dpr;
      const pillH = 13 * dpr;
      for (const ref of freqRefs) {
        const y = ref.isNyq ? waveTop + 0.5 * dpr : waveTop + waveH * (1 - ref.hz / nyquistHz);
        const textW = ctx.measureText(ref.label).width;
        const pillW = textW + padX * 2;
        const pillY = ref.isNyq
          ? waveTop + 4 * dpr
          : Math.max(waveTop + 20 * dpr, Math.min(waveTop + waveH - pillH - 4 * dpr, y - pillH / 2));
        ctx.fillStyle = colors.specLabelBg;
        ctx.fillRect(5 * dpr, pillY, pillW, pillH);
        ctx.fillStyle = ref.isAir ? colors.specAirText : colors.specLabelFg;
        ctx.fillText(ref.label, 5 * dpr + padX, pillY + pillH / 2);
      }
      ctx.restore();
    }

    // 7. Playhead needle + top cap
    if (currentTime >= viewStart && currentTime <= viewEnd) {
      const px = toX(currentTime);
      if (showSpec) {
        ctx.strokeStyle = colors.playhead;
        ctx.lineWidth = 2 * dpr;
        ctx.beginPath();
        ctx.moveTo(px, 0);
        ctx.lineTo(px, waveTop);
        ctx.stroke();

        ctx.strokeStyle = colors.specPlayheadShadow;
        ctx.lineWidth = 3.5 * dpr;
        ctx.beginPath();
        ctx.moveTo(px, waveTop);
        ctx.lineTo(px, height);
        ctx.stroke();

        ctx.strokeStyle = colors.specPlayhead;
        ctx.lineWidth = 1.8 * dpr;
        ctx.beginPath();
        ctx.moveTo(px, waveTop);
        ctx.lineTo(px, height);
        ctx.stroke();
      } else {
        ctx.strokeStyle = colors.playhead;
        ctx.lineWidth = 2 * dpr;
        ctx.beginPath();
        ctx.moveTo(px, 0);
        ctx.lineTo(px, height);
        ctx.stroke();
      }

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
    waveViewMode,
    decodedSpec,
    spectrogramLoading,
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
