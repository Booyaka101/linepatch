import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { ABPlaybackEngine } from './audio/abEngine.js';
import WaveformCanvas from './components/WaveformCanvas.jsx';
import TranscriptView, { formatTime } from './components/TranscriptView.jsx';
import SurgerySidebar from './components/SurgerySidebar.jsx';
import { ExportDialog, LoadMediaDialog, ModelsDialog } from './components/Modals.jsx';

export default function App() {
  const engineRef = useRef(null);
  if (!engineRef.current) {
    engineRef.current = new ABPlaybackEngine();
  }

  const [health, setHealth] = useState(null);
  const [project, setProject] = useState(null);
  const [patchedPeaks, setPatchedPeaks] = useState(null);
  const [activeEdit, setActiveEdit] = useState(null);

  const [selection, setSelection] = useState(null);
  const [task, setTask] = useState('replace');
  const [newText, setNewText] = useState('');
  const [anchor, setAnchor] = useState('');
  const [pitchSemitones, setPitchSemitones] = useState(2);
  const [speedFactor, setSpeedFactor] = useState(1.25);
  const [volumeDb, setVolumeDb] = useState(5);
  const [nonverbalTarget, setNonverbalTarget] = useState('breaths');
  const [removeSide, setRemoveSide] = useState('before');
  const [vocalMode, setVocalMode] = useState(false);
  const [modelVariant, setModelVariant] = useState('flash');
  const [preserveDuration, setPreserveDuration] = useState(true);
  const [trimStartMs, setTrimStartMs] = useState(0);
  const [trimEndMs, setTrimEndMs] = useState(0);
  const [fadeMs, setFadeMs] = useState(35);
  const [eqStrength, setEqStrength] = useState(0.65);

  const [preview, setPreview] = useState(null);
  const [previewError, setPreviewError] = useState(null);

  const [currentTime, setCurrentTime] = useState(0);
  const [playState, setPlayState] = useState({ isPlaying: false, activeTrack: 'A' });
  const [loopSlice, setLoopSlice] = useState(false);
  const [spacebarABMode, setSpacebarABMode] = useState(true);
  const [zoom, setZoom] = useState(1);

  const [busy, setBusy] = useState(false);
  const [statusMsg, setStatusMsg] = useState(null);
  const [errorMsg, setErrorMsg] = useState(null);

  const [loadOpen, setLoadOpen] = useState(false);
  const [exportOpen, setExportOpen] = useState(false);
  const [modelsOpen, setModelsOpen] = useState(false);

  const fetchHealth = useCallback(async () => {
    try {
      const r = await fetch('/api/health');
      if (r.ok) {
        setHealth(await r.json());
      }
    } catch {
      // ignore startup poll errors
    }
  }, []);

  useEffect(() => {
    fetchHealth();
    const id = setInterval(fetchHealth, 6000);
    return () => clearInterval(id);
  }, [fetchHealth]);

  useEffect(() => {
    const engine = engineRef.current;
    engine.subscribe(
      (t) => setCurrentTime(t),
      (st) => setPlayState(st),
    );
    return () => engine.dispose();
  }, []);

  const words = project?.transcript?.words || [];
  const pauses = project?.transcript?.pauses || [];

  const applyProjectPayload = useCallback(async (data) => {
    setProject(data);
    setPatchedPeaks(data.patched_peaks || data.original_peaks);
    setActiveEdit(data.current_edit || null);
    setErrorMsg(null);
    if (data.transcript?.words?.length > 0) {
      setSelection({ start: 0, end: 0 });
    } else {
      setSelection(null);
    }
    const engine = engineRef.current;
    engine.pause();
    await engine.loadTrack('A', `/api/audio/${data.project_id}/original?t=${Date.now()}`);
    await engine.loadTrack('B', `/api/audio/${data.project_id}/patched?t=${Date.now()}`);
    engine.setActiveTrack(data.current_edit ? 'B' : 'A');
  }, []);

  const handleLoadPath = async (path, whisperModel, useWhisperX) => {
    setBusy(true);
    setErrorMsg(null);
    setStatusMsg(`Loading & transcribing ${path}...`);
    try {
      const res = await fetch('/api/load', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ path, whisper_model: whisperModel, use_whisperx: useWhisperX }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'Load failed');
      await applyProjectPayload(data);
      setLoadOpen(false);
      setStatusMsg(`Loaded ${data.media_info.filename} (${data.media_info.sample_rate} Hz, ${data.media_info.channels}ch)`);
    } catch (err) {
      setErrorMsg(err.message);
    } finally {
      setBusy(false);
    }
  };

  const handleUploadFile = async (file, whisperModel, useWhisperX) => {
    setBusy(true);
    setErrorMsg(null);
    setStatusMsg(`Uploading & transcribing ${file.name}...`);
    try {
      const form = new FormData();
      form.append('file', file);
      form.append('whisper_model', whisperModel);
      form.append('use_whisperx', String(useWhisperX));
      const res = await fetch('/api/load-upload', { method: 'POST', body: form });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'Upload failed');
      await applyProjectPayload(data);
      setLoadOpen(false);
      setStatusMsg(`Loaded ${data.media_info.filename}`);
    } catch (err) {
      setErrorMsg(err.message);
    } finally {
      setBusy(false);
    }
  };

  // Live preview of <=24s context window + COOKBOOK instruction
  useEffect(() => {
    if (!project || !selection) {
      setPreview(null);
      setPreviewError(null);
      return;
    }
    const timer = setTimeout(async () => {
      try {
        const res = await fetch('/api/preview-slice', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            project_id: project.project_id,
            start_word_idx: selection.start,
            end_word_idx: selection.end,
            task,
            new_text: newText || '...',
            anchor: anchor || undefined,
            pitch_semitones: pitchSemitones,
            speed_factor: speedFactor,
            volume_db: volumeDb,
            nonverbal_target: nonverbalTarget,
            remove_side: removeSide,
          }),
        });
        const data = await res.json();
        if (!res.ok) {
          setPreviewError(data.error || 'Invalid selection');
          if (data.details?.split_suggestions) {
            setPreview({
              context: {
                slice_start: words[selection.start]?.start || 0,
                slice_end: words[selection.end]?.end || 0,
                slice_duration: data.details.span_duration_sec,
                span_start: words[selection.start]?.start || 0,
                span_end: words[selection.end]?.end || 0,
                span_duration: data.details.span_duration_sec,
                needs_phrase_split: true,
                split_suggestions: data.details.split_suggestions,
              },
              estimated_gen_seconds: 0,
              instruction: '',
            });
          }
          return;
        }
        setPreview(data);
        setPreviewError(null);
      } catch (err) {
        setPreviewError(err.message);
      }
    }, 120);
    return () => clearTimeout(timer);
  }, [project, selection, task, newText, anchor, pitchSemitones, speedFactor, volumeDb, nonverbalTarget, words]);

  // Keep loop window synced when toggle is enabled
  useEffect(() => {
    if (!preview?.context) return;
    engineRef.current.setLoopWindow(loopSlice, preview.context.slice_start, preview.context.slice_end);
  }, [loopSlice, preview]);

  const handleSelectWord = (idx, shiftKey) => {
    setSelection((prev) => {
      if (shiftKey && prev) {
        const a = Math.min(prev.start, idx);
        const b = Math.max(prev.end, idx);
        return { start: a, end: b };
      }
      return { start: idx, end: idx };
    });
    const w = words[idx];
    if (w) {
      engineRef.current.seek(Math.max(0, w.start - 0.15));
    }
  };

  const buildEditBody = () => ({
    project_id: project.project_id,
    start_word_idx: selection.start,
    end_word_idx: selection.end,
    task,
    new_text: newText || undefined,
    anchor: anchor || undefined,
    remove_side: removeSide,
    pitch_semitones: pitchSemitones,
    speed_factor: speedFactor,
    volume_db: volumeDb,
    nonverbal_target: nonverbalTarget,
    vocal_mode: vocalMode || task === 'lyric_edit',
    model_variant: modelVariant,
    num_takes: 2,
    preserve_duration: preserveDuration,
    fade_ms: fadeMs,
  });

  const handleRunPatch = async () => {
    if (!project || !selection) return;
    setBusy(true);
    setErrorMsg(null);
    setStatusMsg(`Running ${modelVariant === 'flash' ? 'AuK-Flash (4-step)' : 'AuK Base'} across 2 seeds...`);
    try {
      const res = await fetch('/api/edit', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(buildEditBody()),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'Patch failed');
      setActiveEdit(data.edit);
      setPatchedPeaks(data.patched_peaks);
      setTrimStartMs(0);
      setTrimEndMs(0);
      await engineRef.current.loadTrack('B', `/api/audio/${project.project_id}/patched?t=${Date.now()}`);
      engineRef.current.setActiveTrack('B');
      setStatusMsg('Patch complete! Press Spacebar to toggle A/B (Original vs Patched) during playback.');
    } catch (err) {
      setErrorMsg(err.message);
    } finally {
      setBusy(false);
    }
  };

  const handleResplice = async (overrideStartMs = trimStartMs, overrideEndMs = trimEndMs) => {
    if (!project || !activeEdit) return;
    setBusy(true);
    setErrorMsg(null);
    try {
      const res = await fetch('/api/resplice', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          project_id: project.project_id,
          candidate_index: activeEdit.selected_candidate_index,
          start_offset_ms: overrideStartMs,
          end_offset_ms: overrideEndMs,
          fade_ms: fadeMs,
          eq_strength: eqStrength,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'Resplice failed');
      setActiveEdit(data.edit);
      setPatchedPeaks(data.patched_peaks);
      await engineRef.current.loadTrack('B', `/api/audio/${project.project_id}/patched?t=${Date.now()}`);
      setStatusMsg(`Re-spliced edges (${overrideStartMs}ms / ${overrideEndMs}ms, fade ${fadeMs}ms).`);
    } catch (err) {
      setErrorMsg(err.message);
    } finally {
      setBusy(false);
    }
  };

  const handleBatchSplit = async () => {
    if (!project || !selection) return;
    setBusy(true);
    setErrorMsg(null);
    setStatusMsg('Patching >24s span sequentially across pause-bounded chunks...');
    try {
      const res = await fetch('/api/edit-split', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(buildEditBody()),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'Batch split failed');
      await applyProjectPayload(data);
      setStatusMsg(`Applied ${data.batch_splits?.length || 0} pause-bounded chunks sequentially.`);
    } catch (err) {
      setErrorMsg(err.message);
    } finally {
      setBusy(false);
    }
  };

  const handleSelectCandidate = async (idx) => {
    if (!project) return;
    setBusy(true);
    try {
      const res = await fetch('/api/audition', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ project_id: project.project_id, candidate_index: idx }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'Failed selecting candidate');
      setActiveEdit(data.edit);
      setPatchedPeaks(data.patched_peaks);
      await engineRef.current.loadTrack('B', `/api/audio/${project.project_id}/patched?t=${Date.now()}`);
      engineRef.current.setActiveTrack('B');
    } catch (err) {
      setErrorMsg(err.message);
    } finally {
      setBusy(false);
    }
  };

  const handleCommit = async () => {
    if (!project) return;
    setBusy(true);
    try {
      const res = await fetch('/api/commit', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ project_id: project.project_id, realign: false }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'Commit failed');
      await applyProjectPayload(data);
      setStatusMsg('Committed patch to working timeline.');
    } catch (err) {
      setErrorMsg(err.message);
    } finally {
      setBusy(false);
    }
  };

  const handleUndo = async () => {
    if (!project) return;
    setBusy(true);
    try {
      const res = await fetch(`/api/undo/${project.project_id}`, { method: 'POST' });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'Undo failed');
      await applyProjectPayload(data);
      setStatusMsg('Reverted last edit.');
    } catch (err) {
      setErrorMsg(err.message);
    } finally {
      setBusy(false);
    }
  };

  const handleExport = async (format, outputPath) => {
    if (!project) return;
    setBusy(true);
    setErrorMsg(null);
    try {
      const res = await fetch('/api/export', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ project_id: project.project_id, format, output_path: outputPath }),
      });
      if (!res.ok) {
        const errData = await res.json();
        throw new Error(errData.error || 'Export failed');
      }
      if (outputPath) {
        const data = await res.json();
        setStatusMsg(`Exported ${data.format.toUpperCase()} to ${data.exported_path}`);
      } else {
        const blob = await res.blob();
        const url = URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = `${project.media_info.filename.replace(/\.[^.]+$/, '')}_patched.${format}`;
        a.click();
        URL.revokeObjectURL(url);
        setStatusMsg(`Downloaded patched.${format}`);
      }
      setExportOpen(false);
    } catch (err) {
      setErrorMsg(err.message);
    } finally {
      setBusy(false);
    }
  };

  const handleDownloadModels = async (variant, includeBase) => {
    await fetch('/api/models/download', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ variant, include_base: includeBase }),
    });
    fetchHealth();
  };

  // Global keyboard shortcuts for instant Spacebar A/B playback
  useEffect(() => {
    const onKeyDown = (e) => {
      const tag = e.target?.tagName?.toLowerCase();
      if (tag === 'input' || tag === 'textarea' || tag === 'select' || e.target?.isContentEditable) {
        return;
      }
      if (e.code === 'Space' && project) {
        e.preventDefault();
        const engine = engineRef.current;
        if (spacebarABMode && engine.isPlaying && engine.bufferB) {
          engine.toggleAB();
        } else if (engine.isPlaying) {
          engine.pause();
        } else {
          engine.play();
        }
      } else if (e.code === 'Tab' && project && engineRef.current.bufferB) {
        e.preventDefault();
        engineRef.current.toggleAB();
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [project, spacebarABMode]);

  const editWindow = useMemo(() => {
    if (!activeEdit?.candidates?.length) return null;
    const cand = activeEdit.candidates.find((c) => c.index === activeEdit.selected_candidate_index) || activeEdit.candidates[0];
    const m = cand.splice_metrics;
    const sr = m.source_sample_rate || 48000;
    return {
      startSec: m.fade_in_start_sample / sr,
      endSec: m.fade_out_end_sample / sr,
    };
  }, [activeEdit]);

  const shoutingBanner =
    activeEdit?.intensity?.shouting_advisory
      ? activeEdit.intensity.advisory_message
      : project?.intensity?.shouting_advisory
        ? project.intensity.advisory_message
        : null;

  const modelsReady = Boolean(health?.models?.ready_for_flash);
  const gpuReady = Boolean(health?.gpu?.cuda_available);

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand-group">
          <div className="brand-mark" aria-hidden="true">LP</div>
          <div>
            <h1 className="brand-title">LinePatch</h1>
            <p className="brand-subtitle">Local Spoken-Word &amp; Sung-Lyric Audio Surgery Workbench</p>
          </div>
        </div>

        <div className="topbar-actions">
          <button type="button" className="status-pill" onClick={() => setModelsOpen(true)}>
            <span className={`dot ${!health ? 'warn' : gpuReady && modelsReady ? 'ok' : gpuReady ? 'warn' : 'err'}`} />
            <span>
              {!health
                ? 'Checking GPU & models...'
                : `${gpuReady ? `${health.gpu.device_name} · ${health.gpu.free_vram_gb} GiB free` : 'CUDA missing'} · ${modelsReady ? 'AuK-Flash Ready' : 'Models Not Cached'}`}
            </span>
          </button>

          <button type="button" className="btn btn-primary" onClick={() => setLoadOpen(true)} disabled={busy}>
            Load Media
          </button>
          <button
            type="button"
            className="btn btn-patch"
            onClick={() => setExportOpen(true)}
            disabled={!project || busy}
          >
            Export
          </button>
        </div>
      </header>

      <div className="banner-stack">
        {shoutingBanner && (
          <div className="banner banner-warn" role="alert">
            <span>{shoutingBanner}</span>
          </div>
        )}
        {errorMsg && (
          <div className="banner banner-error" role="alert">
            <span>{errorMsg}</span>
            <button type="button" className="btn" onClick={() => setErrorMsg(null)}>Dismiss</button>
          </div>
        )}
        {statusMsg && !errorMsg && (
          <div className="banner banner-info" role="status" aria-live="polite">
            <span>{statusMsg}</span>
            <button type="button" className="btn" onClick={() => setStatusMsg(null)}>Hide</button>
          </div>
        )}
      </div>

      <main className="workspace-grid">
        <div className="main-column">
          <section className="panel" aria-labelledby="waveform-heading">
            <div className="panel-header">
              <div>
                <h2 id="waveform-heading" className="panel-title">
                  {project ? `${project.media_info.filename} · ${project.media_info.sample_rate} Hz · ${project.media_info.channels}ch` : 'Waveform Monitor'}
                </h2>
              </div>
              <div style={{ display: 'flex', gap: 6, alignItems: 'center' }}>
                <button type="button" className="btn" onClick={() => setZoom((z) => Math.max(1, z / 2))} disabled={zoom <= 1}>
                  Zoom -
                </button>
                <span className="mono" style={{ fontSize: '0.78rem', color: 'var(--text-muted)' }}>
                  {zoom}x
                </span>
                <button type="button" className="btn" onClick={() => setZoom((z) => Math.min(16, z * 2))} disabled={!project || zoom >= 16}>
                  Zoom +
                </button>
              </div>
            </div>

            <WaveformCanvas
              originalPeaks={project?.original_peaks}
              patchedPeaks={patchedPeaks}
              activeTrack={playState.activeTrack}
              currentTime={currentTime}
              contextWindow={preview?.context}
              editWindow={editWindow}
              pauses={pauses}
              zoom={zoom}
              onSeek={(sec) => engineRef.current.seek(sec)}
              onTrimEdges={(which, deltaMs) => {
                const nextStart = which === 'start' ? Math.max(-80, Math.min(80, trimStartMs + deltaMs)) : trimStartMs;
                const nextEnd = which === 'end' ? Math.max(-80, Math.min(80, trimEndMs + deltaMs)) : trimEndMs;
                setTrimStartMs(nextStart);
                setTrimEndMs(nextEnd);
                handleResplice(nextStart, nextEnd);
              }}
            />

            <div className="transport-bar">
              <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                <button
                  type="button"
                  className="btn btn-primary"
                  disabled={!project}
                  onClick={() => (playState.isPlaying ? engineRef.current.pause() : engineRef.current.play())}
                >
                  {playState.isPlaying ? 'Pause' : 'Play'}
                </button>
                <span className="mono" style={{ fontSize: '0.86rem' }}>
                  {formatTime(currentTime)} / {formatTime(project?.media_info?.duration_sec || 0)}
                </span>
                <label style={{ display: 'inline-flex', alignItems: 'center', gap: 5, fontSize: '0.8rem', color: 'var(--text-muted)' }}>
                  <input
                    type="checkbox"
                    checked={loopSlice}
                    disabled={!preview?.context}
                    onChange={(e) => setLoopSlice(e.target.checked)}
                  />
                  Loop Slice
                </label>
              </div>

              <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                <label style={{ display: 'inline-flex', alignItems: 'center', gap: 5, fontSize: '0.8rem', color: 'var(--text-muted)' }}>
                  <input
                    type="checkbox"
                    checked={spacebarABMode}
                    onChange={(e) => setSpacebarABMode(e.target.checked)}
                  />
                  Spacebar A/B Flip
                </label>

                <div className="ab-group" role="group" aria-label="A B Audition Switch">
                  <button
                    type="button"
                    className={`ab-btn ${playState.activeTrack === 'A' ? 'active-a' : ''}`}
                    disabled={!project}
                    onClick={() => engineRef.current.setActiveTrack('A')}
                  >
                    A · Original
                  </button>
                  <button
                    type="button"
                    className={`ab-btn ${playState.activeTrack === 'B' ? 'active-b' : ''}`}
                    disabled={!project}
                    onClick={() => engineRef.current.setActiveTrack('B')}
                  >
                    B · Patched
                  </button>
                </div>
              </div>
            </div>
          </section>

          <TranscriptView
            words={words}
            pauses={pauses}
            selection={selection}
            contextWindow={preview?.context}
            currentTime={currentTime}
            activeEdit={activeEdit}
            task={task}
            busy={busy}
            onSelectWord={handleSelectWord}
            onApplySplit={(s, e) => setSelection({ start: s, end: e })}
            onBatchSplit={handleBatchSplit}
          />
        </div>

        <SurgerySidebar
          hasProject={Boolean(project)}
          task={task}
          onTaskChange={setTask}
          newText={newText}
          onNewTextChange={setNewText}
          anchor={anchor}
          onAnchorChange={setAnchor}
          removeSide={removeSide}
          onRemoveSideChange={setRemoveSide}
          pitchSemitones={pitchSemitones}
          onPitchChange={setPitchSemitones}
          speedFactor={speedFactor}
          onSpeedChange={setSpeedFactor}
          volumeDb={volumeDb}
          onVolumeChange={setVolumeDb}
          nonverbalTarget={nonverbalTarget}
          onNonverbalChange={setNonverbalTarget}
          vocalMode={vocalMode}
          onVocalModeChange={setVocalMode}
          modelVariant={modelVariant}
          onModelVariantChange={setModelVariant}
          preserveDuration={preserveDuration}
          onPreserveDurationChange={setPreserveDuration}
          trimStartMs={trimStartMs}
          onTrimStartChange={setTrimStartMs}
          trimEndMs={trimEndMs}
          onTrimEndChange={setTrimEndMs}
          fadeMs={fadeMs}
          onFadeMsChange={setFadeMs}
          eqStrength={eqStrength}
          onEqStrengthChange={setEqStrength}
          onApplyResplice={() => handleResplice(trimStartMs, trimEndMs)}
          preview={preview}
          previewError={previewError}
          busy={busy}
          activeEdit={activeEdit}
          onRunPatch={handleRunPatch}
          onSelectCandidate={handleSelectCandidate}
          onCommit={handleCommit}
          onUndo={handleUndo}
          undoDepth={project?.undo_depth || 0}
        />
      </main>

      <LoadMediaDialog
        open={loadOpen}
        onClose={() => setLoadOpen(false)}
        onLoadPath={handleLoadPath}
        onUploadFile={handleUploadFile}
        busy={busy}
      />

      <ExportDialog
        open={exportOpen}
        hasVideo={Boolean(project?.media_info?.has_video)}
        defaultFilename={
          project
            ? `${project.media_info.filename.replace(/\.[^.]+$/, '')}_patched.wav`
            : 'patched.wav'
        }
        onClose={() => setExportOpen(false)}
        onExport={handleExport}
        busy={busy}
      />

      <ModelsDialog
        open={modelsOpen}
        health={health}
        onClose={() => setModelsOpen(false)}
        onDownload={handleDownloadModels}
      />
    </div>
  );
}
