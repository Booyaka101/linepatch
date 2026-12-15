import React, { useEffect, useRef, useState } from 'react';

export function LoadMediaDialog({ open, onClose, onLoadPath, onUploadFile, busy }) {
  const ref = useRef(null);
  const [localPath, setLocalPath] = useState('');
  const [whisperModel, setWhisperModel] = useState('small');
  const [useWhisperX, setUseWhisperX] = useState(false);
  const [dragging, setDragging] = useState(false);

  useEffect(() => {
    const dlg = ref.current;
    if (!dlg) return;
    if (open && !dlg.open) dlg.showModal();
    if (!open && dlg.open) dlg.close();
  }, [open]);

  const submitPath = (e) => {
    e.preventDefault();
    if (!localPath.trim()) return;
    onLoadPath(localPath.trim(), whisperModel, useWhisperX);
  };

  const handleDrop = (e) => {
    e.preventDefault();
    setDragging(false);
    const file = e.dataTransfer?.files?.[0];
    if (file) onUploadFile(file, whisperModel, useWhisperX);
  };

  return (
    <dialog
      ref={ref}
      aria-labelledby="load-dialog-title"
      onCancel={onClose}
      onClose={onClose}
    >
      <h1 id="load-dialog-title" style={{ marginTop: 0, fontSize: '1.15rem' }}>
        Load Local Media
      </h1>
      <form onSubmit={submitPath}>
        <div className="field-group">
          <label htmlFor="local-path-input" className="field-label">
            Local File Path (.wav, .mp3, .flac, .mp4, .mkv)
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
          <div className="field-group" style={{ justifyContent: 'end' }}>
            <label className="switch-row" htmlFor="whisperx-check" style={{ marginBottom: 0 }}>
              <span>Use WhisperX</span>
              <input
                id="whisperx-check"
                type="checkbox"
                checked={useWhisperX}
                onChange={(e) => setUseWhisperX(e.target.checked)}
              />
            </label>
          </div>
        </div>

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
            Or drop an audio/video file here to upload
          </p>
          <label htmlFor="file-upload-input" className="btn file-upload-label">
            Choose File...
            <input
              id="file-upload-input"
              className="sr-only"
              type="file"
              accept=".wav,.mp3,.flac,.mp4,.mkv"
              onChange={(e) => {
                const file = e.target.files?.[0];
                e.target.value = '';
                if (file) onUploadFile(file, whisperModel, useWhisperX);
              }}
            />
          </label>
        </div>

        <div className="dialog-actions">
          <button type="button" className="btn" onClick={onClose} disabled={busy}>
            Cancel
          </button>
          <button type="submit" className="btn btn-primary" disabled={busy || !localPath.trim()}>
            {busy ? 'Transcribing...' : 'Load & Transcribe'}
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
