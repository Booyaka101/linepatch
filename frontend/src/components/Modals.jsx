import React, { useEffect, useRef, useState } from 'react';
import { getAlignerOptions } from '../alignerUtils.js';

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
      <h1 id="load-dialog-title" style={{ marginTop: 0, fontSize: '1.15rem' }}>
        {isSessionTab ? 'Open Saved Session' : 'Load Local Media'}
      </h1>

      <div className="dialog-tabs" role="tablist" aria-label="Load source type">
        <button
          type="button"
          role="tab"
          aria-selected={!isSessionTab}
          className={`dialog-tab ${!isSessionTab ? 'active' : ''}`}
          onClick={() => setMode('media')}
        >
          Load Local Media
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={isSessionTab}
          className={`dialog-tab ${isSessionTab ? 'active' : ''}`}
          onClick={() => setMode('session')}
        >
          Open Saved Session (.linepatch.zip)
        </button>
      </div>

      <form onSubmit={submitPath}>
        {!isSessionTab ? (
          <>
            <div className="field-group">
              <label htmlFor="local-path-input" className="field-label">
                Local File Path (.wav, .mp3, .flac, .mp4, .mkv, or .linepatch.zip)
              </label>
              <input
                id="local-path-input"
                className="input"
                type="text"
                autoFocus
                value={localPath}
                onChange={(e) => setLocalPath(e.target.value)}
                placeholder="D:\Audio\podcast_ep12_48k_stereo.wav"
              />
            </div>

            <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 10 }}>
              <div className="field-group">
                <label htmlFor="whisper-model-select" className="field-label">Whisper Alignment Model</label>
                <select
                  id="whisper-model-select"
                  className="select"
                  value={whisperModel}
                  onChange={(e) => setWhisperModel(e.target.value)}
                >
                  <option value="tiny">tiny (fastest)</option>
                  <option value="small">small (recommended)</option>
                  <option value="large-v3">large-v3 (highest accuracy)</option>
                </select>
              </div>
              <div className="field-group">
                <label htmlFor="aligner-select" className="field-label">Aligner</label>
                <select
                  id="aligner-select"
                  className="select"
                  value={selectedAligner}
                  onChange={(e) => setSelectedAligner(e.target.value)}
                >
                  {alignerOptions.map((opt) => (
                    <option key={opt.id} value={opt.id}>
                      {opt.label}
                    </option>
                  ))}
                </select>
              </div>
            </div>
          </>
        ) : (
          <div className="field-group">
            <label htmlFor="session-path-input" className="field-label">
              Saved Session Archive Path (.linepatch.zip)
            </label>
            <input
              id="session-path-input"
              className="input"
              type="text"
              autoFocus
              value={sessionPath}
              onChange={(e) => setSessionPath(e.target.value)}
              placeholder="D:\Audio\podcast_ep12.linepatch.zip"
            />
          </div>
        )}

        <div
          className={`dropzone ${dragging ? 'dragging' : ''}`}
          onDragOver={(e) => {
            e.preventDefault();
            setDragging(true);
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={handleDrop}
        >
          <p style={{ margin: '0 0 8px', fontSize: '0.88rem', color: 'var(--text-muted)' }}>
            {isSessionTab
              ? 'Or drop a .linepatch.zip archive here to restore session'
              : 'Or drop an audio/video file (or .linepatch.zip) here to upload'}
          </p>
          <label
            htmlFor={isSessionTab ? 'session-upload-input' : 'file-upload-input'}
            className="btn file-upload-label"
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

        <div className="dialog-actions">
          <button type="button" className="btn" onClick={onClose} disabled={busy}>
            Cancel
          </button>
          <button type="submit" className="btn btn-primary" disabled={busy || !activePath.trim()}>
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
      <h1 id="export-dialog-title" style={{ marginTop: 0, fontSize: '1.15rem' }}>
        Export Patched Media
      </h1>
      <form onSubmit={handleSubmit}>
        <div className="field-group">
          <label htmlFor="export-format-select" className="field-label">Container Format</label>
          <select
            id="export-format-select"
            className="select"
            value={format}
            onChange={(e) => setFormat(e.target.value)}
          >
            <option value="wav">Lossless WAV (preserves source Hz &amp; channels)</option>
            <option value="flac">Lossless FLAC</option>
            <option value="mp3">MP3 (320 kbps LAME)</option>
            {hasVideo && <option value="mp4">Re-muxed MP4 (-c:v copy video stream)</option>}
            {hasVideo && <option value="mkv">Re-muxed MKV (-c:v copy video stream)</option>}
          </select>
        </div>

        <div className="field-group">
          <label htmlFor="export-path-input" className="field-label">
            Optional Local Output Path (leave blank to download in browser)
          </label>
          <input
            id="export-path-input"
            className="input"
            type="text"
            value={outputPath}
            onChange={(e) => setOutputPath(e.target.value)}
            placeholder={dynamicPlaceholder}
          />
        </div>

        <div className="dialog-actions">
          <button type="button" className="btn" onClick={onClose} disabled={busy}>
            Cancel
          </button>
          <button type="submit" className="btn btn-patch" disabled={busy}>
            {busy ? 'Exporting...' : 'Export'}
          </button>
        </div>
      </form>
    </dialog>
  );
}

export function ModelsDialog({ open, health, onClose, onDownload }) {
  const ref = useRef(null);

  useEffect(() => {
    const dlg = ref.current;
    if (!dlg) return;
    if (open && !dlg.open) dlg.showModal();
    if (!open && dlg.open) dlg.close();
  }, [open]);

  const models = health?.models || {};
  const gpu = health?.gpu || {};
  const dl = health?.download || {};
  const alignerList = Array.isArray(health?.aligners) ? health.aligners : [];

  return (
    <dialog ref={ref} aria-labelledby="models-dialog-title" onCancel={onClose} onClose={onClose}>
      <h1 id="models-dialog-title" style={{ marginTop: 0, fontSize: '1.15rem' }}>
        Runtime &amp; Model Status
      </h1>

      <div className="instruction-preview mono" style={{ marginBottom: 12 }}>
        <div>GPU: {gpu.cuda_available ? `${gpu.device_name} (${gpu.free_vram_gb} / ${gpu.total_vram_gb} GiB free)` : gpu.reason}</div>
        <div>HF Cache: {models.hf_home || 'default'}</div>
        <div>ffmpeg: {health?.ffmpeg_ok ? 'ready' : health?.ffmpeg_message}</div>
        <div>AuK package: {models.auk_package_installed ? 'installed' : 'missing'}</div>
        <div>audio-separator: {models.audio_separator_installed ? 'installed' : 'not installed (AuK fallback)'}</div>
        <div>tencent/AuK-Flash (MIT): {models.flash_ready ? 'cached' : 'missing'}</div>
        <div>tencent/AuK Base (MIT): {models.base_ready ? 'cached' : 'not cached (optional)'}</div>
        <div>Qwen/Qwen2.5-Omni-3B: {models.qwen_ready ? 'cached' : 'missing'}</div>
        {alignerList.map((a) => (
          <div key={a.id}>
            Aligner ({a.id}): {a.installed ? 'installed' : `not installed${a.extra ? ` (pip install "${a.extra}")` : ''}`}
          </div>
        ))}
      </div>

      <p style={{ fontSize: '0.8rem', color: 'var(--text-muted)', marginTop: 0 }}>
        {models.license_notice}
      </p>

      {dl.status === 'downloading' && (
        <div className="banner banner-info" role="status">
          <span>{dl.message}</span>
        </div>
      )}
      {dl.status === 'failed' && (
        <div className="banner banner-error" role="alert">
          <span>{dl.message}</span>
        </div>
      )}

      <div className="dialog-actions">
        <button type="button" className="btn" onClick={onClose}>
          Close
        </button>
        <button
          type="button"
          className="btn btn-primary"
          disabled={dl.status === 'downloading'}
          onClick={() => onDownload('flash', false)}
        >
          Download AuK-Flash + Qwen3B
        </button>
        <button
          type="button"
          className="btn"
          disabled={dl.status === 'downloading'}
          onClick={() => onDownload('base', true)}
        >
          + Download AuK Base
        </button>
      </div>
    </dialog>
  );
}
