import React, { useEffect, useRef, useState } from 'react';
import { getAlignerOptions } from '../alignerUtils.js';
import { ChevronDownIcon, CloseIcon } from './Icons.jsx';

export function LoadMediaDialog({
  open,
  aligner = 'none',
  aligners,
  onClose,
  onLoadPath,
  onUploadFile,
  onOpenProjectPath,
  onOpenProjectUpload,
  busy,
}) {
  const ref = useRef(null);
  const [mode, setMode] = useState('media');
  const [localPath, setLocalPath] = useState('');
  const [sessionPath, setSessionPath] = useState('');
  const [whisperModel, setWhisperModel] = useState('small');
  const [selectedAligner, setSelectedAligner] = useState(aligner || 'none');
  const [dragging, setDragging] = useState(false);

  useEffect(() => {
    const dlg = ref.current;
    if (!dlg) return;
    if (open && !dlg.open) {
      setMode('media');
      setSelectedAligner(aligner || 'none');
      dlg.showModal();
    }
    if (!open && dlg.open) dlg.close();
  }, [open, aligner]);

  const alignerOptions = getAlignerOptions(aligners);
  const isSessionTab = mode === 'session';
  const activePath = isSessionTab ? sessionPath : localPath;

  const openZipPath = onOpenProjectPath || onLoadPath;
  const openZipFile = onOpenProjectUpload || onUploadFile;

  const submitPath = (e) => {
    e.preventDefault();
    const trimmed = activePath.trim();
    if (!trimmed) return;
    if (isSessionTab || /\.zip$/i.test(trimmed)) {
      openZipPath(trimmed);
      return;
    }
    onLoadPath(trimmed, whisperModel, selectedAligner);
  };

  const handleUploadedFile = (file) => {
    if (!file) return;
    if (isSessionTab || /\.zip$/i.test(file.name || '')) {
      openZipFile(file);
      return;
    }
    onUploadFile(file, whisperModel, selectedAligner);
  };

  const handleDrop = (e) => {
    e.preventDefault();
    setDragging(false);
    const file = e.dataTransfer?.files?.[0];
    handleUploadedFile(file);
  };

  return (
    <dialog
      ref={ref}
      aria-labelledby="load-dialog-title"
      onCancel={onClose}
      onClose={onClose}
    >
      <div className="dialog-head">
        <h2 id="load-dialog-title" className="dialog-title">
          {isSessionTab ? 'Open Saved Session' : 'Load Local Media'}
        </h2>
        <button type="button" className="icon-btn" onClick={onClose} aria-label="Close dialog">
          <CloseIcon />
        </button>
      </div>

      <form onSubmit={submitPath}>
        <div className="dialog-body">
          <div className="seg-bar" role="tablist" aria-label="Load source type">
            <button
              type="button"
              role="tab"
              aria-selected={!isSessionTab}
              className={`seg-opt ${!isSessionTab ? 'active' : ''}`}
              onClick={() => setMode('media')}
            >
              Local Media
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={isSessionTab}
              className={`seg-opt ${isSessionTab ? 'active' : ''}`}
              onClick={() => setMode('session')}
            >
              Saved Session (.zip)
            </button>
          </div>

          {!isSessionTab ? (
            <>
              <div className="field">
                <label htmlFor="local-path-input" className="field-label">
                  Local File Path (.wav, .mp3, .flac, .mp4, .mkv, or .linepatch.zip)
                </label>
                <input
                  id="local-path-input"
                  className="text-input text-input-mono"
                  type="text"
                  autoFocus
                  value={localPath}
                  onChange={(e) => setLocalPath(e.target.value)}
                  placeholder="D:\Audio\podcast_ep12_48k_stereo.wav"
                />
              </div>

              <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 10 }}>
                <div className="field">
                  <label htmlFor="whisper-model-select" className="field-label">Whisper Model</label>
                  <div className="select-wrap">
                    <select
                      id="whisper-model-select"
                      className="custom-select"
                      value={whisperModel}
                      onChange={(e) => setWhisperModel(e.target.value)}
                    >
                      <option value="tiny">tiny (fastest)</option>
                      <option value="small">small (recommended)</option>
                      <option value="large-v3">large-v3 (highest accuracy)</option>
                    </select>
                    <ChevronDownIcon />
                  </div>
                </div>
                <div className="field">
                  <label htmlFor="aligner-select" className="field-label">Aligner</label>
                  <div className="select-wrap">
                    <select
                      id="aligner-select"
                      className="custom-select"
                      value={selectedAligner}
                      onChange={(e) => setSelectedAligner(e.target.value)}
                    >
                      {alignerOptions.map((opt) => (
                        <option key={opt.id} value={opt.id}>
                          {opt.label}
                        </option>
                      ))}
                    </select>
                    <ChevronDownIcon />
                  </div>
                </div>
              </div>
            </>
          ) : (
            <div className="field">
              <label htmlFor="session-path-input" className="field-label">
                Saved Session Archive Path (.linepatch.zip)
              </label>
              <input
                id="session-path-input"
                className="text-input text-input-mono"
                type="text"
                autoFocus
                value={sessionPath}
                onChange={(e) => setSessionPath(e.target.value)}
                placeholder="D:\Audio\podcast_ep12.linepatch.zip"
              />
            </div>
          )}

          <div
            className={`drop-zone ${dragging ? 'dragging' : ''}`}
            onDragOver={(e) => {
              e.preventDefault();
              setDragging(true);
            }}
            onDragLeave={() => setDragging(false)}
            onDrop={handleDrop}
          >
            <span className="drop-tag">{isSessionTab ? 'ARCHIVE' : 'INPUT'}</span>
            <p style={{ margin: 0, fontSize: 12, color: 'var(--ink-2)' }}>
              {isSessionTab
                ? 'Drop a .linepatch.zip archive here to restore session'
                : 'Drop an audio/video file (or .linepatch.zip) here · stays on 127.0.0.1'}
            </p>
            <label
              htmlFor={isSessionTab ? 'session-upload-input' : 'file-upload-input'}
              className="bar-btn file-upload-label"
            >
              {isSessionTab ? 'Choose .linepatch.zip...' : 'Choose File...'}
              <input
                id={isSessionTab ? 'session-upload-input' : 'file-upload-input'}
                className="sr-only"
                type="file"
                accept={isSessionTab ? '.zip,.linepatch.zip' : '.wav,.mp3,.flac,.mp4,.mkv,.zip'}
                onChange={(e) => {
                  const file = e.target.files?.[0];
                  e.target.value = '';
                  handleUploadedFile(file);
                }}
              />
            </label>
          </div>
        </div>

        <div className="dialog-actions">
          <button type="button" className="bar-btn" onClick={onClose} disabled={busy}>
            Cancel
          </button>
          <button type="submit" className="bar-btn bar-btn-primary" disabled={busy || !activePath.trim()}>
            {isSessionTab
              ? busy
                ? 'Opening Session...'
                : 'Open Session'
              : busy
                ? 'Transcribing...'
                : 'Load & Transcribe'}
          </button>
        </div>
      </form>
    </dialog>
  );
}

export function ExportDialog({ open, hasVideo, filenameStem, defaultFilename, onClose, onExport, busy }) {
  const ref = useRef(null);
  const [format, setFormat] = useState('wav');
  const [outputPath, setOutputPath] = useState('');

  useEffect(() => {
    if (!hasVideo && (format === 'mp4' || format === 'mkv')) {
      setFormat('wav');
    }
  }, [hasVideo, format]);

  useEffect(() => {
    const dlg = ref.current;
    if (!dlg) return;
    if (open && !dlg.open) dlg.showModal();
    if (!open && dlg.open) dlg.close();
  }, [open]);

  const dynamicPlaceholder = filenameStem
    ? `${filenameStem}_patched.${format}`
    : `${(defaultFilename || 'patched.wav').replace(/\.(wav|flac|mp3|mp4|mkv)$/i, '')}.${format}`;

  const handleSubmit = (e) => {
    e.preventDefault();
    onExport(format, outputPath.trim() || null);
  };

  return (
    <dialog ref={ref} aria-labelledby="export-dialog-title" onCancel={onClose} onClose={onClose}>
      <div className="dialog-head">
        <h2 id="export-dialog-title" className="dialog-title">
          Export Patched Media
        </h2>
        <button type="button" className="icon-btn" onClick={onClose} aria-label="Close dialog">
          <CloseIcon />
        </button>
      </div>
      <form onSubmit={handleSubmit}>
        <div className="dialog-body">
          <div className="field">
            <label htmlFor="export-format-select" className="field-label">Container Format</label>
            <div className="select-wrap">
              <select
                id="export-format-select"
                className="custom-select"
                value={format}
                onChange={(e) => setFormat(e.target.value)}
              >
                <option value="wav">Lossless WAV (preserves source Hz &amp; channels)</option>
                <option value="flac">Lossless FLAC</option>
                <option value="mp3">MP3 (320 kbps LAME)</option>
                {hasVideo && <option value="mp4">Re-muxed MP4 (-c:v copy video stream)</option>}
                {hasVideo && <option value="mkv">Re-muxed MKV (-c:v copy video stream)</option>}
              </select>
              <ChevronDownIcon />
            </div>
          </div>

          <div className="field">
            <label htmlFor="export-path-input" className="field-label">
              Optional Local Output Path (leave blank to download in browser)
            </label>
            <input
              id="export-path-input"
              className="text-input text-input-mono"
              type="text"
              value={outputPath}
              onChange={(e) => setOutputPath(e.target.value)}
              placeholder={dynamicPlaceholder}
            />
          </div>
        </div>

        <div className="dialog-actions">
          <button type="button" className="bar-btn" onClick={onClose} disabled={busy}>
            Cancel
          </button>
          <button type="submit" className="bar-btn bar-btn-forest" disabled={busy}>
            {busy ? 'Exporting...' : 'Export'}
          </button>
        </div>
      </form>
    </dialog>
  );
}

export function ModelsDialog({ open, health, onClose, onDownload }) {
  const models = health?.models || {};
  const gpu = health?.gpu || {};
  const dl = health?.download || {};
  const alignerList = Array.isArray(health?.aligners) ? health.aligners : [];

  return (
    <>
      {open && <div className="drawer-scrim" onClick={onClose} aria-hidden="true" />}
      <aside
        className={`slide-drawer ${open ? 'open' : ''}`}
        role="dialog"
        aria-modal={open ? 'true' : undefined}
        aria-labelledby="models-drawer-title"
        aria-hidden={!open}
      >
        <div className="drawer-head">
          <h2 id="models-drawer-title">Environment &amp; Model Status</h2>
          <button type="button" className="icon-btn" onClick={onClose} aria-label="Close environment drawer">
            <CloseIcon />
          </button>
        </div>

        <div className="drawer-summary">
          <div className="drawer-stat">
            <span className="drawer-stat-k">Accelerator</span>
            <span className="drawer-stat-v">
              {gpu.cuda_available ? `${gpu.free_vram_gb} / ${gpu.total_vram_gb} GiB free` : 'CUDA missing'}
            </span>
          </div>
          <div className="drawer-stat">
            <span className="drawer-stat-k">Network</span>
            <span className="drawer-stat-v">127.0.0.1 only</span>
          </div>
        </div>

        <div className="drawer-body">
          <div className="kv-table">
            <div className="kv-row">
              <span className="kv-k">GPU</span>
              <span className="kv-v">{gpu.cuda_available ? gpu.device_name : gpu.reason || 'Unavailable'}</span>
            </div>
            <div className="kv-row">
              <span className="kv-k">HF Cache</span>
              <span className="kv-v">{models.hf_home || 'default'}</span>
            </div>
            <div className="kv-row">
              <span className="kv-k">ffmpeg</span>
              <span className="kv-v" style={{ color: health?.ffmpeg_ok ? 'var(--forest)' : 'var(--crimson)' }}>
                {health?.ffmpeg_ok ? 'ready' : health?.ffmpeg_message || 'missing'}
              </span>
            </div>
            <div className="kv-row">
              <span className="kv-k">AuK package</span>
              <span className="kv-v">{models.auk_package_installed ? 'installed' : 'missing'}</span>
            </div>
            <div className="kv-row">
              <span className="kv-k">audio-separator</span>
              <span className="kv-v">{models.audio_separator_installed ? 'installed' : 'AuK fallback'}</span>
            </div>
            <div className="kv-row">
              <span className="kv-k">AuK-Flash (MIT)</span>
              <span className="kv-v" style={{ color: models.flash_ready ? 'var(--forest)' : 'var(--ochre)' }}>
                {models.flash_ready ? 'cached' : 'missing'}
              </span>
            </div>
            <div className="kv-row">
              <span className="kv-k">AuK Base (MIT)</span>
              <span className="kv-v">{models.base_ready ? 'cached' : 'optional'}</span>
            </div>
            <div className="kv-row">
              <span className="kv-k">Qwen2.5-Omni-3B</span>
              <span className="kv-v" style={{ color: models.qwen_ready ? 'var(--forest)' : 'var(--ochre)' }}>
                {models.qwen_ready ? 'cached' : 'missing'}
              </span>
            </div>
            {alignerList.map((a) => (
              <div className="kv-row" key={a.id}>
                <span className="kv-k">Aligner ({a.id})</span>
                <span className="kv-v">
                  {a.installed ? 'installed' : `not installed${a.extra ? ` (${a.extra})` : ''}`}
                </span>
              </div>
            ))}
          </div>

          {models.license_notice && (
            <p style={{ fontSize: 11.5, color: 'var(--ink-3)', margin: 0, lineHeight: 1.5 }}>
              {models.license_notice}
            </p>
          )}

          {dl.status === 'downloading' && (
            <div className="inline-alert alert-info" role="status">
              <span>{dl.message}</span>
            </div>
          )}
          {dl.status === 'failed' && (
            <div className="inline-alert" role="alert">
              <span>{dl.message}</span>
            </div>
          )}
        </div>

        <div className="drawer-footer">
          <button
            type="button"
            className="bar-btn bar-btn-primary"
            style={{ flex: '1 1 auto' }}
            disabled={dl.status === 'downloading'}
            onClick={() => onDownload('flash', false)}
          >
            Download AuK-Flash + Qwen3B
          </button>
          <button
            type="button"
            className="bar-btn"
            disabled={dl.status === 'downloading'}
            onClick={() => onDownload('base', true)}
          >
            + AuK Base
          </button>
        </div>
      </aside>
    </>
  );
}
