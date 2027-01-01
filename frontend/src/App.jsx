import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { ABPlaybackEngine } from './audio/abEngine.js';
import WaveformCanvas from './components/WaveformCanvas.jsx';
import TranscriptView, { formatTime } from './components/TranscriptView.jsx';
import SurgerySidebar from './components/SurgerySidebar.jsx';
import { ExportDialog, LoadMediaDialog, ModelsDialog } from './components/Modals.jsx';

const NONVERBAL_SINGULAR = {
  breaths: 'breath',
  coughs: 'cough',
  laughs: 'laugh',
  sighs: 'sigh',
};

const NONVERBAL_PLURAL = {
  breath: 'breaths',
  cough: 'coughs',
  laugh: 'laughs',
  sigh: 'sighs',
};

function isArchivePath(value) {
  return /\.zip$/i.test((value || '').trim());
}

function downloadBlob(blob, filename) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

async function parseJsonResponse(res, fallbackMsg) {
  const text = await res.text();
  let data = null;
  if (text) {
    try {
      data = JSON.parse(text);
    } catch {
      data = null;
    }
  }
  if (!res.ok) {
    const message = data?.error || data?.detail || (text ? text.slice(0, 200) : '') || `${fallbackMsg} (${res.status})`;
    const err = new Error(message);
    err.details = data?.details;
    throw err;
  }
  return data || {};
}

export default function App() {
  const engineRef = useRef(null);
  if (!engineRef.current) {
    engineRef.current = new ABPlaybackEngine();
  }

  const autoLoadTriggeredRef = useRef(false);
  const prevProjectIdRef = useRef(null);
  const keyHandlerRef = useRef(null);
  const spectrogramCacheRef = useRef(new Map());
  const prevSpecScopeRef = useRef('');

  const [health, setHealth] = useState(null);
  const [project, setProject] = useState(null);
  const [patchedPeaks, setPatchedPeaks] = useState(null);
  const [activeEdit, setActiveEdit] = useState(null);

  const [whisperModel, setWhisperModel] = useState('small');
  const [aligner, setAligner] = useState('none');
  const [overlapSec, setOverlapSec] = useState(1.5);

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
  const [realignOnCommit, setRealignOnCommit] = useState(false);
  const [trimStartMs, setTrimStartMs] = useState(0);
  const [trimEndMs, setTrimEndMs] = useState(0);
  const [fadeMs, setFadeMs] = useState(35);
  const [eqStrength, setEqStrength] = useState(0.65);

  const [preview, setPreview] = useState(null);
  const [previewError, setPreviewError] = useState(null);

  const [currentTime, setCurrentTime] = useState(0);
  const [playState, setPlayState] = useState({ isPlaying: false, activeTrack: 'A' });
  const [loopSlice, setLoopSlice] = useState(false);
  const [loopMode, setLoopMode] = useState('splice');
  const [spacebarABMode, setSpacebarABMode] = useState(true);
  const [zoom, setZoom] = useState(1);
  const [viewStartSec, setViewStartSec] = useState(0);
  const [waveViewMode, setWaveViewMode] = useState('wave');
  const [spectrogram, setSpectrogram] = useState(null);
  const [spectrogramLoading, setSpectrogramLoading] = useState(false);
  const [respliceVersions, setRespliceVersions] = useState({});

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

  const syncMetricsFromCandidate = useCallback((cand) => {
    const m = cand?.splice_metrics;
    if (!m) {
      setTrimStartMs(0);
      setTrimEndMs(0);
      return;
    }
    setTrimStartMs(Math.round(m.start_offset_ms ?? 0));
    setTrimEndMs(Math.round(m.end_offset_ms ?? 0));
    if (typeof m.fade_ms === 'number') {
      setFadeMs(Math.round(m.fade_ms));
    }
  }, []);

  const preloadCandidateTakes = useCallback(async (projectId, editData) => {
    if (!editData?.candidates?.length) return;
    const engine = engineRef.current;
    engine.clearCandidateBuffers();
    const ts = Date.now();
    const activeIdx = editData.selected_candidate_index ?? editData.candidates[0].index;

    try {
      await engine.loadCandidateBuffer(activeIdx, `/api/audio/${projectId}/candidate-${activeIdx}?t=${ts}`);
      engine.activateCandidateBuffer(activeIdx, { switchTrack: true });
    } catch {
      await engine.loadTrack('B', `/api/audio/${projectId}/patched?t=${ts}`);
      engine.setActiveTrack('B');
    }

    const others = editData.candidates.filter((c) => c.index !== activeIdx);
    Promise.all(
      others.map((c) =>
        engine
          .loadCandidateBuffer(c.index, `/api/audio/${projectId}/candidate-${c.index}?t=${ts}`)
          .catch(() => null),
      ),
    );
  }, []);

  const applyProjectPayload = useCallback(async (data) => {
    const isNewProject = prevProjectIdRef.current !== data.project_id;
    prevProjectIdRef.current = data.project_id;

    setProject(data);
    setPatchedPeaks(data.patched_peaks || data.original_peaks);
    setActiveEdit(data.current_edit || null);
    setErrorMsg(null);

    if (isNewProject) {
      setZoom(1);
      setViewStartSec(0);
      spectrogramCacheRef.current.clear();
      prevSpecScopeRef.current = '';
      setSpectrogram(null);
      setRespliceVersions({});
    }

    setSelection((prev) => {
      const len = data.transcript?.words?.length || 0;
      if (len === 0) return null;
      if (prev && !isNewProject) {
        const s = Math.max(0, Math.min(len - 1, prev.start));
        const e = Math.max(s, Math.min(len - 1, prev.end));
        return { start: s, end: e };
      }
      return { start: 0, end: 0 };
    });

    const engine = engineRef.current;
    engine.pause();
    engine.clearCandidateBuffers();

    const ts = Date.now();
    await engine.loadTrack('A', `/api/audio/${data.project_id}/original?t=${ts}`);

    if (data.current_edit?.candidates?.length) {
      const activeCand =
        data.current_edit.candidates.find((c) => c.index === data.current_edit.selected_candidate_index) ||
        data.current_edit.candidates[0];
      syncMetricsFromCandidate(activeCand);
      await preloadCandidateTakes(data.project_id, data.current_edit);
    } else {
      setTrimStartMs(0);
      setTrimEndMs(0);
      await engine.loadTrack('B', `/api/audio/${data.project_id}/patched?t=${ts}`);
      engine.setActiveTrack((data.undo_depth || 0) > 0 ? 'B' : 'A');
    }
  }, [preloadCandidateTakes, syncMetricsFromCandidate]);

  const runSessionLoad = useCallback(
    async (loadingMessage, requestFn, fallbackError, { successLabel = 'Loaded', onSuccess } = {}) => {
      autoLoadTriggeredRef.current = true;
      setBusy(true);
      setErrorMsg(null);
      setStatusMsg(loadingMessage);
      try {
        const res = await requestFn();
        const data = await parseJsonResponse(res, fallbackError);
        onSuccess?.(data);
        await applyProjectPayload(data);
        setLoadOpen(false);
        const patchCount = data.history?.length || 0;
        const patchSuffix = patchCount > 0 ? ` · ${patchCount} ${patchCount === 1 ? 'patch' : 'patches'}` : '';
        setStatusMsg(
          `${successLabel} ${data.media_info.filename} (${data.media_info.sample_rate} Hz, ${data.media_info.channels}ch${patchSuffix})`,
        );
      } catch (err) {
        setErrorMsg(err.message);
      } finally {
        setBusy(false);
      }
    },
    [applyProjectPayload],
  );

  const handleOpenProjectPath = useCallback(
    (path) =>
      runSessionLoad(
        `Opening saved session ${path}...`,
        () =>
          fetch('/api/project/open', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ path }),
          }),
        'Open session failed',
        { successLabel: 'Opened session' },
      ),
    [runSessionLoad],
  );

  const handleOpenProjectUpload = useCallback(
    (file) => {
      const form = new FormData();
      form.append('file', file);
      return runSessionLoad(
        `Uploading saved session ${file.name}...`,
        () => fetch('/api/project/open-upload', { method: 'POST', body: form }),
        'Open session upload failed',
        { successLabel: 'Opened session' },
      );
    },
    [runSessionLoad],
  );

  const handleLoadPath = useCallback(
    (path, wm = 'small', al = 'none') => {
      if (isArchivePath(path)) {
        return handleOpenProjectPath(path);
      }
      const nextAligner = al || 'none';
      return runSessionLoad(
        `Loading & transcribing ${path}...`,
        () =>
          fetch('/api/load', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
              path,
              whisper_model: wm,
              use_whisperx: nextAligner === 'whisperx',
              aligner: nextAligner,
            }),
          }),
        'Load failed',
        {
          onSuccess: () => {
            setWhisperModel(wm);
            setAligner(nextAligner);
          },
        },
      );
    },
    [handleOpenProjectPath, runSessionLoad],
  );

  const handleUploadFile = useCallback(
    (file, wm, al = 'none') => {
      if (isArchivePath(file?.name)) {
        return handleOpenProjectUpload(file);
      }
      const nextAligner = al || 'none';
      const form = new FormData();
      form.append('file', file);
      form.append('whisper_model', wm);
      form.append('use_whisperx', String(nextAligner === 'whisperx'));
      form.append('aligner', nextAligner);
      return runSessionLoad(
        `Uploading & transcribing ${file.name}...`,
        () => fetch('/api/load-upload', { method: 'POST', body: form }),
        'Upload failed',
        {
          onSuccess: () => {
            setWhisperModel(wm);
            setAligner(nextAligner);
          },
        },
      );
    },
    [handleOpenProjectUpload, runSessionLoad],
  );

  // Auto-load ?file=... query parameter on mount
  useEffect(() => {
    if (autoLoadTriggeredRef.current) return;
    const params = new URLSearchParams(window.location.search);
    const urlFile = params.get('file');
    if (urlFile && urlFile.trim()) {
      handleLoadPath(urlFile.trim(), whisperModel, aligner);
    }
  }, [handleLoadPath, whisperModel, aligner]);

  // Auto-load backend initial_file (e.g. `linepatch ui <file>`) if nothing loaded yet
  useEffect(() => {
    if (autoLoadTriggeredRef.current || project || busy) return;
    if (health?.initial_file) {
      handleLoadPath(health.initial_file, whisperModel, aligner);
    }
  }, [health?.initial_file, project, busy, handleLoadPath, whisperModel, aligner]);

  // Live preview of <=24s context window + COOKBOOK instruction
  useEffect(() => {
    if (!project || !selection) {
      setPreview(null);
      setPreviewError(null);
      return;
    }
    let cancelled = false;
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
        if (cancelled) return;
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
          } else {
            setPreview(null);
          }
          return;
        }
        setPreview(data);
        setPreviewError(null);
      } catch (err) {
        if (cancelled) return;
        setPreview(null);
        setPreviewError(err.message);
      }
    }, 120);
    return () => {
      cancelled = true;
      clearTimeout(timer);
    };
  }, [project, selection, task, newText, anchor, pitchSemitones, speedFactor, volumeDb, nonverbalTarget, removeSide, words]);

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

  const activeLoopBounds = useMemo(() => {
    const dur = project?.media_info?.duration_sec || engineRef.current.duration || 0;
    if (loopMode === 'splice' && editWindow) {
      const start = Math.max(0, editWindow.startSec - 1.5);
      const end = dur > 0 ? Math.min(dur, editWindow.endSec + 1.5) : editWindow.endSec + 1.5;
      return { start, end: Math.max(start + 0.1, end) };
    }
    if (preview?.context) {
      return { start: preview.context.slice_start, end: preview.context.slice_end };
    }
    if (editWindow) {
      const start = Math.max(0, editWindow.startSec - 1.5);
      const end = dur > 0 ? Math.min(dur, editWindow.endSec + 1.5) : editWindow.endSec + 1.5;
      return { start, end: Math.max(start + 0.1, end) };
    }
    return null;
  }, [loopMode, editWindow, preview, project]);

  // Keep loop window synced when toggle or bounds update
  useEffect(() => {
    if (!activeLoopBounds) {
      engineRef.current.setLoopWindow(false, 0, 0);
      return;
    }
    engineRef.current.setLoopWindow(loopSlice, activeLoopBounds.start, activeLoopBounds.end);
  }, [loopSlice, activeLoopBounds]);

  // Keep zoomed waveform page synced with moving playhead during playback
  const totalDuration = project?.original_peaks?.duration_sec || project?.media_info?.duration_sec || 0;

  const specVariant = playState.activeTrack === 'B' ? 'patched' : 'original';

  const editVersionKey = useMemo(() => {
    if (!project) return 'none';
    if (specVariant === 'original') return 'orig';
    if (activeEdit) {
      const idx = activeEdit.selected_candidate_index ?? 0;
      const rv = respliceVersions[`${activeEdit.edit_id || 'draft'}:${idx}`] || 0;
      return `e:${activeEdit.edit_id || 'draft'}:c:${idx}:r:${rv}`;
    }
    const histKey = (project.history || [])
      .map((h, i) => h.edit_id || `${i}-${h.task || ''}`)
      .join(',');
    return `w:${project.undo_depth || 0}:${project.redo_depth || 0}:${histKey}`;
  }, [project, specVariant, activeEdit, respliceVersions]);

  // Lazily fetch and cache spectrogram slices when Mix or Spec view mode is active
  useEffect(() => {
    if (waveViewMode === 'wave' || !project || totalDuration <= 0) {
      setSpectrogramLoading(false);
      return undefined;
    }

    const effectiveZoom = Math.max(1, zoom || 1);
    const viewDur = totalDuration / effectiveZoom;
    const maxStart = Math.max(0, totalDuration - viewDur);
    const clampedStart = Math.max(0, Math.min(maxStart, viewStartSec));
    const clampedEnd = Math.min(totalDuration, clampedStart + viewDur);
    const reqStart = Number(clampedStart.toFixed(3));
    const reqEnd = Number(Math.max(reqStart + 0.05, clampedEnd).toFixed(3));

    const scopeKey = `${project.project_id}|${specVariant}|${editVersionKey}`;
    const cacheKey = `${scopeKey}|${reqStart.toFixed(3)}|${reqEnd.toFixed(3)}`;

    const cached = spectrogramCacheRef.current.get(cacheKey);
    if (cached) {
      spectrogramCacheRef.current.delete(cacheKey);
      spectrogramCacheRef.current.set(cacheKey, cached);
      prevSpecScopeRef.current = scopeKey;
      setSpectrogram(cached);
      setSpectrogramLoading(false);
      return undefined;
    }

    const scopeChanged = prevSpecScopeRef.current !== scopeKey;
    prevSpecScopeRef.current = scopeKey;
    if (scopeChanged) {
      setSpectrogram(null);
    }
    setSpectrogramLoading(true);

    let cancelled = false;
    const controller = new AbortController();
    const delayMs = scopeChanged ? 0 : 90;

    const timer = setTimeout(async () => {
      try {
        const qs = new URLSearchParams({
          start_sec: String(reqStart),
          end_sec: String(reqEnd),
          max_cols: '480',
          n_bins: '72',
        });
        const res = await fetch(
          `/api/spectrogram/${project.project_id}/${specVariant}?${qs.toString()}`,
          { signal: controller.signal },
        );
        if (!res.ok) {
          if (!cancelled) setSpectrogramLoading(false);
          return;
        }
        const data = await res.json();
        if (cancelled) return;
        const cache = spectrogramCacheRef.current;
        cache.set(cacheKey, data);
        while (cache.size > 32) {
          const oldestKey = cache.keys().next().value;
          cache.delete(oldestKey);
        }
        setSpectrogram(data);
      } catch (err) {
        if (err?.name === 'AbortError') return;
      } finally {
        if (!cancelled) {
          setSpectrogramLoading(false);
        }
      }
    }, delayMs);

    return () => {
      cancelled = true;
      clearTimeout(timer);
      controller.abort();
    };
  }, [waveViewMode, project, totalDuration, zoom, viewStartSec, specVariant, editVersionKey]);
  useEffect(() => {
    if (!playState.isPlaying || zoom <= 1 || totalDuration <= 0) return;
    const viewDur = totalDuration / zoom;
    const maxStart = Math.max(0, totalDuration - viewDur);
    if (currentTime < viewStartSec || currentTime > viewStartSec + viewDur) {
      const next = Math.max(0, Math.min(maxStart, currentTime - viewDur * 0.15));
      setViewStartSec(next);
    }
  }, [playState.isPlaying, currentTime, zoom, totalDuration, viewStartSec]);

  const handleTaskChange = (nextTask) => {
    setTask(nextTask);
    if (nextTask === 'add_nonverbal' && NONVERBAL_SINGULAR[nonverbalTarget]) {
      setNonverbalTarget(NONVERBAL_SINGULAR[nonverbalTarget]);
    } else if (nextTask === 'remove_nonverbal' && NONVERBAL_PLURAL[nonverbalTarget]) {
      setNonverbalTarget(NONVERBAL_PLURAL[nonverbalTarget]);
    }
  };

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
      const seekSec = Math.max(0, w.start - 0.15);
      engineRef.current.seek(seekSec);
      if (zoom > 1 && totalDuration > 0) {
        const viewDur = totalDuration / zoom;
        if (seekSec < viewStartSec || seekSec > viewStartSec + viewDur) {
          const maxStart = Math.max(0, totalDuration - viewDur);
          setViewStartSec(Math.max(0, Math.min(maxStart, seekSec - viewDur * 0.25)));
        }
      }
    }
  };

  const buildEditBody = (extra = {}) => ({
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
    eq_strength: eqStrength,
    whisper_model: whisperModel,
    use_whisperx: aligner === 'whisperx',
    aligner,
    ...extra,
  });

  const runPendingEditRequest = async (endpoint, body, loadingMsg, fallbackErr, formatSuccessMsg) => {
    if (!project || !selection) return;
    setBusy(true);
    setErrorMsg(null);
    setStatusMsg(loadingMsg);
    try {
      const res = await fetch(endpoint, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
      });
      const data = await parseJsonResponse(res, fallbackErr);
      setActiveEdit(data.edit);
      setPatchedPeaks(data.patched_peaks);
      if (typeof data.redo_depth === 'number') {
        setProject((prev) => (prev ? { ...prev, redo_depth: data.redo_depth } : prev));
      }
      setTrimStartMs(0);
      setTrimEndMs(0);
      await preloadCandidateTakes(project.project_id, data.edit);
      setStatusMsg(formatSuccessMsg(data));
    } catch (err) {
      setErrorMsg(err.message);
    } finally {
      setBusy(false);
    }
  };

  const handleRunPatch = () =>
    runPendingEditRequest(
      '/api/edit',
      buildEditBody(),
      `Running ${modelVariant === 'flash' ? 'AuK-Flash (4-step)' : 'AuK Base'} across 2 seeds...`,
      'Patch failed',
      () => 'Patch complete! Press Spacebar or B to toggle A/B (Original vs Patched) during playback.',
    );

  const handleOverlapChain = () => {
    const clampedOverlap = Math.max(0.25, Math.min(8.0, Number(overlapSec) || 1.5));
    return runPendingEditRequest(
      '/api/edit-overlap-chain',
      buildEditBody({ overlap_sec: clampedOverlap }),
      `Running overlap-add chained surgery (${clampedOverlap.toFixed(2)}s overlap)...`,
      'Overlap-chain failed',
      (data) => {
        const chain = data.edit?.overlap_chain?.active_take;
        const seamStatus = chain?.all_seams_continuous === false ? 'seam warning' : 'seams continuous';
        return `Overlap-chained ${chain?.num_chunks || 1} chunk(s) (${seamStatus}). Press Spacebar or B to A/B.`;
      },
    );
  };

  const handleResplice = async (overrideStartMs = trimStartMs, overrideEndMs = trimEndMs) => {
    if (!project || !activeEdit) return;
    setBusy(true);
    setErrorMsg(null);
    try {
      const targetIdx = activeEdit.selected_candidate_index;
      const res = await fetch('/api/resplice', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          project_id: project.project_id,
          candidate_index: targetIdx,
          start_offset_ms: overrideStartMs,
          end_offset_ms: overrideEndMs,
          fade_ms: fadeMs,
          eq_strength: eqStrength,
        }),
      });
      const data = await parseJsonResponse(res, 'Resplice failed');
      setActiveEdit(data.edit);
      setPatchedPeaks(data.patched_peaks);
      const rvKey = `${activeEdit.edit_id || 'draft'}:${targetIdx}`;
      setRespliceVersions((prev) => ({ ...prev, [rvKey]: (prev[rvKey] || 0) + 1 }));

      const engine = engineRef.current;
      const ts = Date.now();
      const keepB = engine.activeTrack === 'B';
      try {
        await engine.loadCandidateBuffer(targetIdx, `/api/audio/${project.project_id}/candidate-${targetIdx}?t=${ts}`);
        engine.activateCandidateBuffer(targetIdx, { switchTrack: keepB });
      } catch {
        await engine.loadTrack('B', `/api/audio/${project.project_id}/patched?t=${ts}`);
      }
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
      const data = await parseJsonResponse(res, 'Batch split failed');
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
    const preCand = activeEdit?.candidates?.find((c) => c.index === idx);
    if (preCand) {
      syncMetricsFromCandidate(preCand);
    }
    const swappedInstant = engineRef.current.activateCandidateBuffer(idx, { switchTrack: true });

    setBusy(true);
    setErrorMsg(null);
    try {
      const res = await fetch('/api/audition', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ project_id: project.project_id, candidate_index: idx }),
      });
      const data = await parseJsonResponse(res, 'Failed selecting candidate');
      setActiveEdit(data.edit);
      setPatchedPeaks(data.patched_peaks);
      const cand = data.edit?.candidates?.find((c) => c.index === idx);
      if (cand) {
        syncMetricsFromCandidate(cand);
      }
      if (!swappedInstant) {
        const ts = Date.now();
        try {
          await engineRef.current.loadCandidateBuffer(idx, `/api/audio/${project.project_id}/candidate-${idx}?t=${ts}`);
          engineRef.current.activateCandidateBuffer(idx, { switchTrack: true });
        } catch {
          await engineRef.current.loadTrack('B', `/api/audio/${project.project_id}/patched?t=${ts}`);
          engineRef.current.setActiveTrack('B');
        }
      }
    } catch (err) {
      setErrorMsg(err.message);
    } finally {
      setBusy(false);
    }
  };

  const handleCommit = async () => {
    if (!project) return;
    setBusy(true);
    setErrorMsg(null);
    if (realignOnCommit) {
      setStatusMsg('Committing patch & re-aligning transcript...');
    }
    try {
      const res = await fetch('/api/commit', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          project_id: project.project_id,
          realign: realignOnCommit,
          whisper_model: whisperModel,
          use_whisperx: aligner === 'whisperx',
          aligner,
        }),
      });
      const data = await parseJsonResponse(res, 'Commit failed');
      await applyProjectPayload(data);
      setStatusMsg(realignOnCommit ? 'Committed patch & re-aligned transcript.' : 'Committed patch to working timeline.');
    } catch (err) {
      setErrorMsg(err.message);
    } finally {
      setBusy(false);
    }
  };

  const handleDiscardDraft = async () => {
    if (!project || !activeEdit) return;
    setBusy(true);
    setErrorMsg(null);
    try {
      const res = await fetch(`/api/discard/${project.project_id}`, { method: 'POST' });
      const data = await parseJsonResponse(res, 'Discard draft failed');
      await applyProjectPayload(data);
      setStatusMsg('Discarded pending draft without changing commit history.');
    } catch (err) {
      setErrorMsg(err.message);
    } finally {
      setBusy(false);
    }
  };

  const handleUndo = async () => {
    if (!project) return;
    setBusy(true);
    setErrorMsg(null);
    try {
      const res = await fetch(`/api/undo/${project.project_id}`, { method: 'POST' });
      const data = await parseJsonResponse(res, 'Undo failed');
      await applyProjectPayload(data);
      setStatusMsg('Reverted last edit.');
    } catch (err) {
      setErrorMsg(err.message);
    } finally {
      setBusy(false);
    }
  };

  const handleRedo = async () => {
    if (!project) return;
    setBusy(true);
    setErrorMsg(null);
    try {
      const res = await fetch(`/api/redo/${project.project_id}`, { method: 'POST' });
      const data = await parseJsonResponse(res, 'Redo failed');
      await applyProjectPayload(data);
      setStatusMsg('Re-applied undone edit.');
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
        await parseJsonResponse(res, 'Export failed');
      }
      if (outputPath) {
        const data = await parseJsonResponse(res, 'Export failed');
        setStatusMsg(`Exported ${(data.format || format).toUpperCase()} to ${data.exported_path}`);
      } else {
        const blob = await res.blob();
        downloadBlob(blob, `${project.media_info.filename.replace(/\.[^.]+$/, '')}_patched.${format}`);
        setStatusMsg(`Downloaded patched.${format}`);
      }
      setExportOpen(false);
    } catch (err) {
      setErrorMsg(err.message);
    } finally {
      setBusy(false);
    }
  };

  const handleSaveSession = async () => {
    if (!project) return;
    setBusy(true);
    setErrorMsg(null);
    try {
      const res = await fetch('/api/project/save', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ project_id: project.project_id, output_path: null }),
      });
      if (!res.ok) {
        await parseJsonResponse(res, 'Save session failed');
      }
      const blob = await res.blob();
      const saveName = `${filenameStem || 'linepatch_session'}.linepatch.zip`;
      downloadBlob(blob, saveName);
      setStatusMsg(`Saved session ${saveName}`);
    } catch (err) {
      setErrorMsg(err.message);
    } finally {
      setBusy(false);
    }
  };

  const handleExportReport = async () => {
    if (!project) return;
    setBusy(true);
    setErrorMsg(null);
    try {
      const res = await fetch(`/api/project/${project.project_id}/report`);
      const data = await parseJsonResponse(res, 'Report export failed');
      const reportName =
        data.filename && data.filename.endsWith('.md')
          ? data.filename
          : `${filenameStem || 'linepatch'}_patch_report.md`;
      const blob = new Blob([data.markdown || ''], { type: 'text/markdown;charset=utf-8' });
      downloadBlob(blob, reportName);
      setStatusMsg(`Downloaded ${reportName}`);
    } catch (err) {
      setErrorMsg(err.message);
    } finally {
      setBusy(false);
    }
  };

  const handleDownloadModels = async (variant, includeBase) => {
    setErrorMsg(null);
    try {
      const res = await fetch('/api/models/download', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ variant, include_base: includeBase }),
      });
      await parseJsonResponse(res, 'Model download request failed');
      await fetchHealth();
    } catch (err) {
      setErrorMsg(err.message);
    }
  };

  const handleZoomStep = (direction) => {
    const levels = [1, 2, 4, 8, 16, 32, 64];
    let nextZoom = zoom;
    if (direction > 0) {
      nextZoom = levels.find((l) => l > zoom + 0.05) ?? 64;
    } else {
      nextZoom = [...levels].reverse().find((l) => l < zoom - 0.05) ?? 1;
    }
    if (totalDuration <= 0) {
      setZoom(nextZoom);
      setViewStartSec(0);
      return;
    }
    const curViewDur = totalDuration / Math.max(1, zoom);
    const curCenter = viewStartSec + curViewDur / 2;
    const playheadInView = currentTime >= viewStartSec && currentTime <= viewStartSec + curViewDur;
    const anchorSec = playheadInView ? currentTime : curCenter;
    const nextViewDur = totalDuration / nextZoom;
    const maxStart = Math.max(0, totalDuration - nextViewDur);
    setZoom(nextZoom);
    setViewStartSec(Math.max(0, Math.min(maxStart, anchorSec - nextViewDur / 2)));
  };

  const handleZoomSpan = () => {
    if (totalDuration <= 0) return;
    let targetStart = 0;
    let targetEnd = totalDuration;
    if (editWindow) {
      const pad = Math.max(0.35, (editWindow.endSec - editWindow.startSec) * 0.35);
      targetStart = Math.max(0, editWindow.startSec - pad);
      targetEnd = Math.min(totalDuration, editWindow.endSec + pad);
    } else if (preview?.context) {
      targetStart = Math.max(0, preview.context.slice_start);
      targetEnd = Math.min(totalDuration, preview.context.slice_end);
    } else if (selection && words.length) {
      targetStart = Math.max(0, (words[selection.start]?.start || 0) - 0.8);
      targetEnd = Math.min(totalDuration, (words[selection.end]?.end || totalDuration) + 0.8);
    }
    const spanDur = Math.max(0.25, targetEnd - targetStart);
    const nextZoom = Math.max(1, Math.min(64, Math.round((totalDuration / spanDur) * 10) / 10));
    const nextViewDur = totalDuration / nextZoom;
    const maxStart = Math.max(0, totalDuration - nextViewDur);
    const center = (targetStart + targetEnd) / 2;
    setZoom(nextZoom);
    setViewStartSec(Math.max(0, Math.min(maxStart, center - nextViewDur / 2)));
  };

  // Global DAW keyboard shortcuts (preserves natural Tab navigation & control Space activation)
  keyHandlerRef.current = (e) => {
    if (loadOpen || exportOpen || modelsOpen) return;

    const el = e.target;
    const tag = el?.tagName?.toLowerCase();
    const isTextField =
      tag === 'input' ||
      tag === 'textarea' ||
      tag === 'select' ||
      Boolean(el?.isContentEditable);
    if (isTextField) return;

    const engine = engineRef.current;

    if ((e.ctrlKey || e.metaKey) && !e.altKey) {
      if (e.code === 'KeyZ' && !e.shiftKey) {
        if (project && !busy && (project.undo_depth || 0) > 0) {
          e.preventDefault();
          handleUndo();
        }
        return;
      }
      if ((e.code === 'KeyZ' && e.shiftKey) || (e.code === 'KeyY' && !e.shiftKey)) {
        if (project && !busy && (project.redo_depth || 0) > 0) {
          e.preventDefault();
          handleRedo();
        }
        return;
      }
      return;
    }

    if (e.ctrlKey || e.metaKey || e.altKey) return;

    if (e.code === 'Space') {
      const isInteractiveControl =
        tag === 'button' ||
        tag === 'a' ||
        tag === 'summary' ||
        Boolean(el?.closest?.('button, a, summary, [role="button"]'));
      if (isInteractiveControl) return;
      if (!project) return;
      e.preventDefault();
      if (spacebarABMode && engine.isPlaying && engine.bufferB) {
        engine.toggleAB();
      } else if (engine.isPlaying) {
        engine.pause();
      } else {
        engine.play();
      }
      return;
    }

    if (e.code === 'KeyB' || e.code === 'Backslash') {
      if (project && engine.bufferB) {
        e.preventDefault();
        engine.toggleAB();
      }
      return;
    }

    if (e.code === 'KeyK') {
      if (project) {
        e.preventDefault();
        if (engine.isPlaying) engine.pause();
        else engine.play();
      }
      return;
    }

    if (e.code === 'KeyL') {
      if (project && activeLoopBounds) {
        e.preventDefault();
        setLoopSlice((v) => !v);
      }
      return;
    }

    if (e.code === 'Digit1' || e.code === 'Digit2') {
      const targetIdx = e.code === 'Digit1' ? 0 : 1;
      if (activeEdit?.candidates?.some((c) => c.index === targetIdx) && !busy) {
        e.preventDefault();
        handleSelectCandidate(targetIdx);
      }
      return;
    }

    if (e.code === 'BracketLeft' || e.code === 'BracketRight') {
      if (activeEdit && !busy) {
        e.preventDefault();
        const delta = e.code === 'BracketLeft' ? -5 : 5;
        const nextStart = e.shiftKey ? trimStartMs : Math.max(-80, Math.min(80, trimStartMs + delta));
        const nextEnd = e.shiftKey ? Math.max(-80, Math.min(80, trimEndMs + delta)) : trimEndMs;
        if (nextStart !== trimStartMs || nextEnd !== trimEndMs) {
          setTrimStartMs(nextStart);
          setTrimEndMs(nextEnd);
          handleResplice(nextStart, nextEnd);
        }
      }
    }
  };

  useEffect(() => {
    const onKeyDown = (e) => keyHandlerRef.current?.(e);
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, []);

  const shoutingBanner =
    activeEdit?.intensity?.shouting_advisory
      ? activeEdit.intensity.advisory_message
      : project?.intensity?.shouting_advisory
        ? project.intensity.advisory_message
        : null;

  const modelsReady = Boolean(health?.models?.ready_for_flash);
  const gpuReady = Boolean(health?.gpu?.cuda_available);
  const filenameStem = project ? project.media_info.filename.replace(/\.[^.]+$/, '') : '';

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
            className="btn"
            onClick={handleSaveSession}
            disabled={!project || busy}
            title="Save project session, transcript, and edit history as .linepatch.zip"
          >
            Save Session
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
              <div style={{ display: 'flex', gap: 6, alignItems: 'center', flexWrap: 'wrap' }}>
                <div className="ab-group" role="group" aria-label="Waveform display mode">
                  {[
                    { id: 'wave', label: 'Wave' },
                    { id: 'mix', label: 'Mix' },
                    { id: 'spec', label: 'Spec' },
                  ].map((m) => (
                    <button
                      key={m.id}
                      type="button"
                      className={`ab-btn ${waveViewMode === m.id ? 'active-mode' : ''}`}
                      aria-pressed={waveViewMode === m.id}
                      onClick={() => setWaveViewMode(m.id)}
                    >
                      {m.label}
                    </button>
                  ))}
                </div>
                <button
                  type="button"
                  className="btn"
                  onClick={handleZoomSpan}
                  disabled={!project || (!editWindow && !preview?.context && !selection)}
                  title="Snap zoom to active splice or context span"
                >
                  Zoom Span
                </button>
                {zoom > 1 && (
                  <button
                    type="button"
                    className="btn"
                    onClick={() => {
                      setZoom(1);
                      setViewStartSec(0);
                    }}
                  >
                    1x
                  </button>
                )}
                <button type="button" className="btn" onClick={() => handleZoomStep(-1)} disabled={zoom <= 1}>
                  Zoom -
                </button>
                <span className="mono" style={{ fontSize: '0.78rem', color: 'var(--text-muted)' }}>
                  {zoom}x
                </span>
                <button type="button" className="btn" onClick={() => handleZoomStep(1)} disabled={!project || zoom >= 64}>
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
              viewStartSec={viewStartSec}
              trimStartMs={trimStartMs}
              trimEndMs={trimEndMs}
              waveViewMode={waveViewMode}
              spectrogram={spectrogram}
              spectrogramLoading={spectrogramLoading}
              onSeek={(sec) => engineRef.current.seek(sec)}
              onZoomChange={setZoom}
              onViewStartChange={setViewStartSec}
              onTrimEdges={(which, deltaMs) => {
                const nextStart = which === 'start' ? Math.max(-80, Math.min(80, trimStartMs + deltaMs)) : trimStartMs;
                const nextEnd = which === 'end' ? Math.max(-80, Math.min(80, trimEndMs + deltaMs)) : trimEndMs;
                setTrimStartMs(nextStart);
                setTrimEndMs(nextEnd);
                handleResplice(nextStart, nextEnd);
              }}
            />

            <div className="transport-bar">
              <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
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
                    disabled={!activeLoopBounds}
                    onChange={(e) => setLoopSlice(e.target.checked)}
                  />
                  Loop Slice
                </label>
                <select
                  aria-label="Loop window mode"
                  className="select loop-select"
                  value={loopMode}
                  disabled={!project}
                  onChange={(e) => setLoopMode(e.target.value)}
                >
                  <option value="splice">Splice (±1.5s)</option>
                  <option value="slice">Context Slice</option>
                </select>
              </div>

              <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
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

            <div className="kbd-bar" aria-label="Keyboard shortcuts">
              <span><kbd>Space</kbd> / <kbd>B</kbd> A/B Flip</span>
              <span><kbd>K</kbd> Play/Pause</span>
              <span><kbd>L</kbd> Loop</span>
              <span><kbd>1</kbd>/<kbd>2</kbd> Take</span>
              <span><kbd>[</kbd>/<kbd>]</kbd> Trim Start (<kbd>Shift</kbd> End)</span>
              <span><kbd>Ctrl+Z</kbd> Undo / <kbd>Ctrl+Shift+Z</kbd> Redo</span>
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
            onOverlapChain={handleOverlapChain}
            overlapSec={overlapSec}
            onOverlapSecChange={setOverlapSec}
          />
        </div>

        <SurgerySidebar
          hasProject={Boolean(project)}
          task={task}
          onTaskChange={handleTaskChange}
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
          aligner={aligner}
          onAlignerChange={setAligner}
          aligners={health?.aligners}
          overlapSec={overlapSec}
          onOverlapSecChange={setOverlapSec}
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
          onBatchSplit={handleBatchSplit}
          onOverlapChain={handleOverlapChain}
          onSelectCandidate={handleSelectCandidate}
          onCommit={handleCommit}
          onDiscardDraft={handleDiscardDraft}
          onUndo={handleUndo}
          onRedo={handleRedo}
          undoDepth={project?.undo_depth || 0}
          redoDepth={project?.redo_depth || 0}
          realignOnCommit={realignOnCommit}
          onRealignOnCommitChange={setRealignOnCommit}
          history={project?.history || []}
          onExportReport={handleExportReport}
        />
      </main>

      <LoadMediaDialog
        open={loadOpen}
        aligner={aligner}
        aligners={health?.aligners}
        onClose={() => setLoadOpen(false)}
        onLoadPath={handleLoadPath}
        onUploadFile={handleUploadFile}
        onOpenProjectPath={handleOpenProjectPath}
        onOpenProjectUpload={handleOpenProjectUpload}
        busy={busy}
      />

      <ExportDialog
        open={exportOpen}
        hasVideo={Boolean(project?.media_info?.has_video)}
        filenameStem={filenameStem}
        defaultFilename={
          filenameStem
            ? `${filenameStem}_patched.wav`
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
