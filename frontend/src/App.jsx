import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { ABPlaybackEngine } from './audio/abEngine.js';
import WaveformCanvas from './components/WaveformCanvas.jsx';
import TranscriptView, { formatTime } from './components/TranscriptView.jsx';
import SurgerySidebar from './components/SurgerySidebar.jsx';
import { ExportDialog, LoadMediaDialog, ModelsDialog } from './components/Modals.jsx';
import {
  BrandMark,
  ChevronDownIcon,
  CloseIcon,
  DownloadIcon,
  FolderIcon,
  MoonIcon,
  PauseIcon,
  PlayIcon,
  SunIcon,
} from './components/Icons.jsx';

function readThemeStorage() {
  try {
    return window.localStorage.getItem('booyaka:theme');
  } catch {
    return null;
  }
}

function writeThemeStorage(theme) {
  try {
    window.localStorage.setItem('booyaka:theme', theme);
  } catch {
    // ignore storage quota/privacy errors
  }
}

function resolveInitialTheme() {
  const docTheme = document.documentElement.dataset.theme;
  if (docTheme === 'dark' || docTheme === 'light') return docTheme;
  const saved = readThemeStorage();
  if (saved === 'dark' || saved === 'light') return saved;
  return window.matchMedia?.('(prefers-color-scheme: dark)').matches ? 'dark' : 'light';
}

function broadcastThemeMessage(theme) {
  const origin = window.location.origin;
  document.querySelectorAll('iframe').forEach((frame) => {
    try {
      frame.contentWindow?.postMessage({ type: 'booyaka:theme', theme }, origin);
    } catch {
      // ignore unreachable frame
    }
  });
  if (window.parent && window.parent !== window) {
    try {
      window.parent.postMessage({ type: 'booyaka:theme', theme }, origin);
    } catch {
      // ignore cross-origin parent
    }
  }
}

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
  const [shortcutsOpen, setShortcutsOpen] = useState(false);
  const [theme, setTheme] = useState(resolveInitialTheme);

  // Sync theme to document root, localStorage, and same-origin iframes/parent
  useEffect(() => {
    document.documentElement.dataset.theme = theme;
  }, [theme]);

  useEffect(() => {
    const onMessage = (ev) => {
      if (ev.origin !== window.location.origin) return;
      const next = ev.data?.type === 'booyaka:theme' ? ev.data.theme : null;
      if (next === 'dark' || next === 'light') {
        setTheme(next);
        writeThemeStorage(next);
      }
    };
    window.addEventListener('message', onMessage);
    return () => window.removeEventListener('message', onMessage);
  }, []);

  const handleToggleTheme = () => {
    const next = theme === 'dark' ? 'light' : 'dark';
    setTheme(next);
    document.documentElement.dataset.theme = next;
    writeThemeStorage(next);
    broadcastThemeMessage(next);
  };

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

  // Global DAW + Booyaka workbench keyboard shortcuts
  keyHandlerRef.current = (e) => {
    if (e.key === 'Escape') {
      if (shortcutsOpen) {
        e.preventDefault();
        setShortcutsOpen(false);
        return;
      }
      if (modelsOpen) {
        e.preventDefault();
        setModelsOpen(false);
        return;
      }
      return;
    }

    // Ctrl+Enter / Cmd+Enter triggers primary patch action even from text fields
    if ((e.ctrlKey || e.metaKey) && !e.altKey && e.key === 'Enter') {
      if (!loadOpen && !exportOpen && !modelsOpen && project && !busy && !preview?.context?.needs_phrase_split) {
        e.preventDefault();
        handleRunPatch();
      }
      return;
    }

    if (loadOpen || exportOpen || modelsOpen) return;

    const el = e.target;
    const tag = el?.tagName?.toLowerCase();
    const isTextField =
      tag === 'input' ||
      tag === 'textarea' ||
      tag === 'select' ||
      Boolean(el?.isContentEditable);
    if (isTextField) return;

    if (!e.ctrlKey && !e.metaKey && !e.altKey) {
      if (e.key === '?') {
        e.preventDefault();
        setShortcutsOpen((v) => !v);
        return;
      }
      if (e.key === '/') {
        const searchEl = document.getElementById('transcript-search-input');
        if (searchEl) {
          e.preventDefault();
          searchEl.focus();
          searchEl.select?.();
        }
        return;
      }
    }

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
  const selectedSpanDur =
    selection && words.length
      ? Math.max(0, (words[selection.end]?.end || 0) - (words[selection.start]?.start || 0))
      : null;
  const gpuStatusClass = !health ? 'telem-warn' : gpuReady && modelsReady ? 'telem-ok' : gpuReady ? 'telem-warn' : 'telem-err';
  const gpuStatusLabel = !health
    ? 'PROBING'
    : gpuReady
      ? `${health.gpu.free_vram_gb}G FREE`
      : 'NO CUDA';

  return (
    <div className="studio-shell">
      <header className="topbar" data-hide-embed>
        <div className="topbar-left">
          <BrandMark />
          <span className="brand-name">linepatch</span>
          <span className="brand-sep" aria-hidden="true">/</span>
          <span className="brand-sub">AUDIO SURGERY</span>
          <span className="brand-ver">v1.2.0</span>
        </div>

        <nav className="topbar-tabs" role="tablist" aria-label="Waveform display mode">
          {[
            { id: 'wave', label: 'Wave' },
            { id: 'mix', label: 'Mix' },
            { id: 'spec', label: 'Spec' },
          ].map((m) => (
            <button
              key={m.id}
              type="button"
              role="tab"
              aria-selected={waveViewMode === m.id}
              className={`mode-tab ${waveViewMode === m.id ? 'active' : ''}`}
              onClick={() => setWaveViewMode(m.id)}
            >
              {m.label}
            </button>
          ))}
        </nav>

        <div className="topbar-right">
          <button
            type="button"
            className="telemetry-btn"
            onClick={() => setModelsOpen(true)}
            title="Open environment and model status drawer"
          >
            <span className={`telem-seg ${gpuStatusClass}`}>
              <span className="telem-dot" />
              {gpuStatusLabel}
            </span>
            <span className="telem-seg">
              {modelsReady ? 'AUK READY' : 'MODELS'}
            </span>
          </button>

          <button
            type="button"
            className="icon-btn"
            onClick={() => setShortcutsOpen((v) => !v)}
            aria-label="Keyboard shortcuts"
            title="Keyboard shortcuts (?)"
          >
            ?
          </button>

          <button
            type="button"
            className="icon-btn"
            onClick={handleToggleTheme}
            aria-label={theme === 'dark' ? 'Switch to light theme' : 'Switch to dark theme'}
            title={theme === 'dark' ? 'Switch to Pure Paper (light)' : 'Switch to Crisp Obsidian (dark)'}
          >
            {theme === 'dark' ? <SunIcon /> : <MoonIcon />}
          </button>
        </div>
      </header>

      <div className="studio-body">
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

        <main className="studio-stage" aria-label="Studio stage">
          <div className="metric-bar">
            <div className="metric-ledger">
              <span className="metric-seg">
                <span className="metric-k">Media</span>
                <span className="metric-v" title={project?.media_info?.filename || ''}>
                  {project ? project.media_info.filename : 'none'}
                </span>
              </span>
              <span className="metric-seg">
                <span className="metric-k">Format</span>
                <span className="metric-v">
                  {project ? `${project.media_info.sample_rate}Hz ${project.media_info.channels}ch` : '--'}
                </span>
              </span>
              <span className="metric-seg">
                <span className="metric-k">Dur</span>
                <span className="metric-v">{project ? formatTime(totalDuration) : '--'}</span>
              </span>
              <span className="metric-seg">
                <span className="metric-k">Words</span>
                <span className="metric-v">{project ? words.length : 0}</span>
              </span>
              <span className="metric-seg">
                <span className="metric-k">Patches</span>
                <span className={`metric-v ${(project?.undo_depth || 0) > 0 ? 'metric-ok' : ''}`}>
                  {project?.undo_depth || 0}
                </span>
              </span>
              {selectedSpanDur !== null && (
                <span className="metric-seg">
                  <span className="metric-k">Span</span>
                  <span className={`metric-v ${selectedSpanDur > 24 ? 'metric-err' : ''}`}>
                    {selectedSpanDur.toFixed(2)}s
                  </span>
                </span>
              )}
            </div>

            <div className="metric-actions">
              <button
                type="button"
                className={`bar-btn ${!project ? 'bar-btn-primary' : ''}`}
                onClick={() => setLoadOpen(true)}
                disabled={busy}
              >
                <FolderIcon />
                Load Media
              </button>
              <button
                type="button"
                className="bar-btn"
                onClick={handleSaveSession}
                disabled={!project || busy}
                title="Save project session, transcript, and edit history as .linepatch.zip"
              >
                Save Session
              </button>
              <button
                type="button"
                className={`bar-btn ${project ? 'bar-btn-forest' : ''}`}
                onClick={() => setExportOpen(true)}
                disabled={!project || busy}
              >
                <DownloadIcon />
                Export
              </button>
            </div>
          </div>

          {(shoutingBanner || errorMsg || statusMsg) && (
            <div className="banner-stack">
              {shoutingBanner && (
                <div className="inline-alert alert-warn" role="alert">
                  <span>{shoutingBanner}</span>
                </div>
              )}
              {errorMsg && (
                <div className="inline-alert" role="alert">
                  <span>{errorMsg}</span>
                  <button type="button" className="bar-btn bar-btn-compact" onClick={() => setErrorMsg(null)}>
                    Dismiss
                  </button>
                </div>
              )}
              {statusMsg && !errorMsg && (
                <div className="inline-alert alert-info" role="status" aria-live="polite">
                  <span>{statusMsg}</span>
                  <button type="button" className="bar-btn bar-btn-compact" onClick={() => setStatusMsg(null)}>
                    Hide
                  </button>
                </div>
              )}
            </div>
          )}

          {!project ? (
            <section className="stage-idle stage-dots" aria-label="Getting started">
              <div className="idle-wrap">
                <div className="idle-hero">
                  <div className="idle-eyebrow">Local Audio Surgery Instrument</div>
                  <h1>Patch a word or sung lyric without losing the room.</h1>
                  <p>
                    Align every word locally, isolate a silence-snapped window up to 24 seconds, generate two AuK candidate takes, verify round-trip transcription, and crossfade only the edited span back into the untouched stereo or video file.
                  </p>
                  <div className="idle-actions">
                    <button
                      type="button"
                      className="bar-btn bar-btn-primary"
                      style={{ height: 34, padding: '0 14px' }}
                      onClick={() => setLoadOpen(true)}
                      disabled={busy}
                    >
                      <FolderIcon />
                      Load Media or Session
                    </button>
                    <button
                      type="button"
                      className="bar-btn"
                      style={{ height: 34, padding: '0 14px' }}
                      onClick={() => setModelsOpen(true)}
                    >
                      Check GPU &amp; Models
                    </button>
                  </div>
                </div>

                <div className="pipe-strip" aria-label="Pipeline stages">
                  <div className="pipe-node">
                    <span className="pipe-num">01</span>
                    <span className="pipe-name">Align</span>
                    <span className="pipe-desc">faster-whisper</span>
                  </div>
                  <div className="pipe-node">
                    <span className="pipe-num">02</span>
                    <span className="pipe-name">Isolate</span>
                    <span className="pipe-desc">&lt;=24s silence snap</span>
                  </div>
                  <div className="pipe-node">
                    <span className="pipe-num">03</span>
                    <span className="pipe-name">AuK Surgery</span>
                    <span className="pipe-desc">2 ranked takes</span>
                  </div>
                  <div className="pipe-node">
                    <span className="pipe-num">04</span>
                    <span className="pipe-name">Splice</span>
                    <span className="pipe-desc">LUFS + crossfade</span>
                  </div>
                </div>

                <div className="spec-table" aria-label="Workbench specifications">
                  <div className="spec-cell">
                    <span className="spec-k">Loopback Only</span>
                    <span className="spec-v">127.0.0.1 · zero upload</span>
                  </div>
                  <div className="spec-cell">
                    <span className="spec-k">Bit-Exact Stereo</span>
                    <span className="spec-v">35 ms raised-cosine splice</span>
                  </div>
                  <div className="spec-cell">
                    <span className="spec-k">Zero CDN</span>
                    <span className="spec-v">Christo Bosch / Booyaka101</span>
                  </div>
                </div>
              </div>
            </section>
          ) : (
            <div className="stage-active">
              <div className="waveform-panel">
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
              </div>

              <div className="result-bar">
                <div className="result-left">
                  <button
                    type="button"
                    className="bar-btn bar-btn-primary"
                    disabled={!project}
                    onClick={() => (playState.isPlaying ? engineRef.current.pause() : engineRef.current.play())}
                  >
                    {playState.isPlaying ? <PauseIcon /> : <PlayIcon />}
                    {playState.isPlaying ? 'Pause' : 'Play'}
                  </button>
                  <span className="time-readout">
                    {formatTime(currentTime)} <span className="time-readout-dim">/ {formatTime(totalDuration)}</span>
                  </span>

                  <label
                    className={`toggle-chip ${!activeLoopBounds ? 'is-disabled' : ''}`}
                    htmlFor="loop-slice-toggle"
                  >
                    <span className="sw-control sw-compact">
                      <input
                        id="loop-slice-toggle"
                        type="checkbox"
                        className="sw-input"
                        checked={loopSlice}
                        disabled={!activeLoopBounds}
                        onChange={(e) => setLoopSlice(e.target.checked)}
                      />
                      <span className="sw-track" aria-hidden="true"><span className="sw-thumb" /></span>
                    </span>
                    <span>Loop</span>
                  </label>

                  <div className="select-wrap">
                    <select
                      aria-label="Loop window mode"
                      className="custom-select custom-select-compact"
                      value={loopMode}
                      disabled={!project}
                      onChange={(e) => setLoopMode(e.target.value)}
                    >
                      <option value="splice">Splice (+/-1.5s)</option>
                      <option value="slice">Context Slice</option>
                    </select>
                    <ChevronDownIcon />
                  </div>
                </div>

                <div className="result-right">
                  <div className="zoom-group">
                    <button
                      type="button"
                      className="bar-btn bar-btn-compact"
                      onClick={handleZoomSpan}
                      disabled={!project || (!editWindow && !preview?.context && !selection)}
                      title="Snap zoom to active splice or context span"
                    >
                      Zoom Span
                    </button>
                    {zoom > 1 && (
                      <button
                        type="button"
                        className="bar-btn bar-btn-compact"
                        onClick={() => {
                          setZoom(1);
                          setViewStartSec(0);
                        }}
                      >
                        1x
                      </button>
                    )}
                    <button
                      type="button"
                      className="bar-btn bar-btn-compact"
                      onClick={() => handleZoomStep(-1)}
                      disabled={zoom <= 1}
                      aria-label="Zoom out"
                    >
                      -
                    </button>
                    <span className="zoom-val">{zoom}x</span>
                    <button
                      type="button"
                      className="bar-btn bar-btn-compact"
                      onClick={() => handleZoomStep(1)}
                      disabled={!project || zoom >= 64}
                      aria-label="Zoom in"
                    >
                      +
                    </button>
                  </div>

                  <label className="toggle-chip" htmlFor="spacebar-ab-toggle">
                    <span className="sw-control sw-compact">
                      <input
                        id="spacebar-ab-toggle"
                        type="checkbox"
                        className="sw-input"
                        checked={spacebarABMode}
                        onChange={(e) => setSpacebarABMode(e.target.checked)}
                      />
                      <span className="sw-track" aria-hidden="true"><span className="sw-thumb" /></span>
                    </span>
                    <span>Space A/B</span>
                  </label>

                  <div className="seg-bar seg-bar-compact" role="group" aria-label="A B Audition Switch">
                    <button
                      type="button"
                      className={`seg-opt ${playState.activeTrack === 'A' ? 'active-a' : ''}`}
                      disabled={!project}
                      onClick={() => engineRef.current.setActiveTrack('A')}
                    >
                      A · Orig
                    </button>
                    <button
                      type="button"
                      className={`seg-opt ${playState.activeTrack === 'B' ? 'active-b' : ''}`}
                      disabled={!project}
                      onClick={() => engineRef.current.setActiveTrack('B')}
                    >
                      B · Patched
                    </button>
                  </div>
                </div>
              </div>

              <TranscriptView
                words={words}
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

              <div className="stage-footer">
                <div className="kbd-bar" aria-label="Keyboard shortcuts">
                  <span><kbd>Space</kbd>/<kbd>B</kbd> A/B</span>
                  <span><kbd>K</kbd> Play</span>
                  <span><kbd>L</kbd> Loop</span>
                  <span><kbd>1</kbd>/<kbd>2</kbd> Take</span>
                  <span><kbd>[</kbd>/<kbd>]</kbd> Trim (<kbd>Shift</kbd> End)</span>
                  <span><kbd>/</kbd> Search</span>
                  <span><kbd>Ctrl+Z</kbd> Undo</span>
                </div>
                <span className="mono">Booyaka101 · 127.0.0.1</span>
              </div>
            </div>
          )}
        </main>
      </div>

      {shortcutsOpen && (
        <div className="shortcuts-popover" role="dialog" aria-label="Keyboard shortcuts">
          <h2>
            <span>Shortcuts</span>
            <button
              type="button"
              className="icon-btn"
              style={{ width: 22, height: 22 }}
              onClick={() => setShortcutsOpen(false)}
              aria-label="Close shortcuts"
            >
              <CloseIcon />
            </button>
          </h2>
          <div className="shortcut-row"><span>Run AuK patch</span><kbd>Ctrl+Enter</kbd></div>
          <div className="shortcut-row"><span>Search transcript</span><kbd>/</kbd></div>
          <div className="shortcut-row"><span>Toggle shortcuts</span><kbd>?</kbd></div>
          <div className="shortcut-row"><span>Close drawers</span><kbd>Esc</kbd></div>
          <div className="shortcut-row"><span>Live A/B flip</span><kbd>Space / B</kbd></div>
          <div className="shortcut-row"><span>Play / Pause</span><kbd>K</kbd></div>
          <div className="shortcut-row"><span>Toggle splice loop</span><kbd>L</kbd></div>
          <div className="shortcut-row"><span>Switch candidate take</span><kbd>1 / 2</kbd></div>
          <div className="shortcut-row"><span>Nudge start trim</span><kbd>[ / ]</kbd></div>
          <div className="shortcut-row"><span>Nudge end trim</span><kbd>Shift+[ / ]</kbd></div>
          <div className="shortcut-row"><span>Undo / Redo</span><kbd>Ctrl+Z / Ctrl+Shift+Z</kbd></div>
        </div>
      )}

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
