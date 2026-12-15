import React, { useEffect, useRef, useState } from 'react';

export default function WaveformCanvas({
  originalPeaks,
  patchedPeaks,
  activeTrack,
  currentTime,
  contextWindow,
  editWindow,
  pauses,
  zoom,
  onSeek,
  onTrimEdges,
}) {
  const canvasRef = useRef(null);
  const dragRef = useRef(null);
  const [hoverHandle, setHoverHandle] = useState(null);

  const duration = originalPeaks?.duration_sec || 0;
  const viewDuration = duration > 0 ? duration / Math.max(1, zoom) : 0;
  const halfView = viewDuration / 2;
  let viewStart = Math.max(0, currentTime - halfView);
  if (viewStart + viewDuration > duration) {
    viewStart = Math.max(0, duration - viewDuration);
  }
  const viewEnd = viewStart + viewDuration;

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const dpr = window.devicePixelRatio || 1;
    const rect = canvas.getBoundingClientRect();
    const width = Math.max(300, Math.floor(rect.width * dpr));
    const height = Math.max(140, Math.floor(rect.height * dpr));
    if (canvas.width !== width || canvas.height !== height) {
      canvas.width = width;
      canvas.height = height;
    }

    const ctx = canvas.getContext('2d');
    ctx.clearRect(0, 0, width, height);
    ctx.fillStyle = '#070a10';
    ctx.fillRect(0, 0, width, height);

    if (!originalPeaks || !originalPeaks.mins || originalPeaks.mins.length === 0 || viewDuration <= 0) {
      ctx.fillStyle = '#687993';
      ctx.font = `${14 * dpr}px sans-serif`;
      ctx.fillText('Load a .wav, .mp3, .flac, .mp4, or .mkv file to view waveform', 20 * dpr, height / 2);
      return;
    }

    const toX = (sec) => ((sec - viewStart) / viewDuration) * width;

    // 1. Highlight <=24s context window
    if (contextWindow) {
      const cx1 = toX(contextWindow.slice_start);
      const cx2 = toX(contextWindow.slice_end);
      ctx.fillStyle = 'rgba(56, 189, 248, 0.12)';
      ctx.fillRect(cx1, 0, Math.max(2, cx2 - cx1), height);

      // Highlight selected word span
      const sx1 = toX(contextWindow.span_start);
      const sx2 = toX(contextWindow.span_end);
      ctx.fillStyle = 'rgba(245, 158, 11, 0.24)';
      ctx.fillRect(sx1, 0, Math.max(2, sx2 - sx1), height);
    }

    // 2. Highlight active patched splice region & trim handles
    if (editWindow) {
      const ex1 = toX(editWindow.startSec);
      const ex2 = toX(editWindow.endSec);
      ctx.fillStyle = 'rgba(34, 197, 94, 0.16)';
      ctx.fillRect(ex1, 0, Math.max(2, ex2 - ex1), height);

      // Interactive edge trim bars
      ctx.fillStyle = '#4ade80';
      ctx.fillRect(ex1 - 1.5 * dpr, 0, 3 * dpr, height);
      ctx.fillRect(ex2 - 1.5 * dpr, 0, 3 * dpr, height);
      ctx.fillRect(ex1 - 5 * dpr, 0, 10 * dpr, 12 * dpr);
      ctx.fillRect(ex2 - 5 * dpr, 0, 10 * dpr, 12 * dpr);
    }

    // 3. Draw pause markers along bottom
    if (pauses && pauses.length) {
      ctx.fillStyle = 'rgba(148, 163, 184, 0.35)';
      for (const p of pauses) {
        if (p.end < viewStart || p.start > viewEnd) continue;
        const px = toX(p.center);
        ctx.fillRect(px - 1, height - 10 * dpr, 2, 10 * dpr);
      }
    }

    // 4. Center axis line
    const midY = height / 2;
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.2)';
    ctx.lineWidth = 1 * dpr;
    ctx.beginPath();
    ctx.moveTo(0, midY);
    ctx.lineTo(width, midY);
    ctx.stroke();

    // 5. Render waveform bars
    const drawWave = (peaks, color, alpha = 1.0) => {
      if (!peaks?.mins?.length) return;
      const n = peaks.mins.length;
      const startBucket = Math.max(0, Math.floor((viewStart / duration) * n));
      const endBucket = Math.min(n - 1, Math.ceil((viewEnd / duration) * n));
      ctx.save();
      ctx.globalAlpha = alpha;
      ctx.fillStyle = color;
      const barStep = Math.max(1, Math.floor((endBucket - startBucket) / (width / (1.5 * dpr))));
      for (let i = startBucket; i <= endBucket; i += barStep) {
        const t = (i / n) * duration;
        const x = toX(t);
        const minV = peaks.mins[i];
        const maxV = peaks.maxs[i];
        const yTop = midY - maxV * (midY * 0.88);
        const yBot = midY - minV * (midY * 0.88);
        const h = Math.max(1.5 * dpr, yBot - yTop);
        ctx.fillRect(x, yTop, Math.max(1.5 * dpr, (width / (endBucket - startBucket + 1)) * barStep), h);
      }
      ctx.restore();
    };

    if (activeTrack === 'B' && patchedPeaks) {
      drawWave(originalPeaks, '#38bdf8', 0.25);
      drawWave(patchedPeaks, '#22c55e', 0.92);
    } else {
      drawWave(originalPeaks, '#38bdf8', 0.9);
    }

    // 6. Playhead needle
    if (currentTime >= viewStart && currentTime <= viewEnd) {
      const px = toX(currentTime);
      ctx.strokeStyle = '#f8fafc';
      ctx.lineWidth = 2 * dpr;
      ctx.beginPath();
      ctx.moveTo(px, 0);
      ctx.lineTo(px, height);
      ctx.stroke();
    }
  }, [originalPeaks, patchedPeaks, activeTrack, currentTime, contextWindow, editWindow, pauses, zoom, duration, viewStart, viewEnd, viewDuration]);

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

  const handlePointerDown = (e) => {
    if (!duration || viewDuration <= 0 || !canvasRef.current) return;
    const handle = detectEdgeHandle(e.clientX);
    if (handle && onTrimEdges) {
      dragRef.current = { handle, originX: e.clientX, startSec: editWindow.startSec, endSec: editWindow.endSec };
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
  };

  const handlePointerUp = (e) => {
    if (!dragRef.current || !onTrimEdges || !canvasRef.current) return;
    const rect = canvasRef.current.getBoundingClientRect();
    const deltaSec = ((e.clientX - dragRef.current.originX) / rect.width) * viewDuration;
    const deltaMs = Math.max(-80, Math.min(80, Math.round(deltaSec * 1000)));
    const which = dragRef.current.handle;
    dragRef.current = null;
    if (Math.abs(deltaMs) >= 2) {
      onTrimEdges(which, deltaMs);
    }
  };

  return (
    <div className="waveform-wrap">
      <canvas
        ref={canvasRef}
        className="waveform-canvas"
        style={{ cursor: hoverHandle ? 'ew-resize' : 'crosshair' }}
        onPointerDown={handlePointerDown}
        onPointerMove={handlePointerMove}
        onPointerUp={handlePointerUp}
        aria-label="Audio waveform timeline. Click to seek or drag green splice edges to fine-trim."
      />
    </div>
  );
}
