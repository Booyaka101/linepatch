import React from 'react';
import { formatTime } from './TranscriptView.jsx';

const TASKS = [
  { id: 'replace', label: 'Replace' },
  { id: 'insert_before', label: 'Insert Before' },
  { id: 'insert_after', label: 'Insert After' },
  { id: 'remove', label: 'Remove' },
  { id: 'lyric_edit', label: 'Rewrite Lyrics' },
  { id: 'pitch', label: 'Pitch (+/-1..3)' },
  { id: 'speed', label: 'Speed' },
  { id: 'volume', label: 'Volume (dB)' },
  { id: 'remove_nonverbal', label: 'Remove Breaths' },
  { id: 'dereverb', label: 'De-reverb' },
  { id: 'denoise', label: 'Denoise' },
  { id: 'enhance', label: 'Enhance Speech' },
];

export default function SurgerySidebar({
  hasProject,
  task,
  onTaskChange,
  newText,
  onNewTextChange,
  anchor,
  onAnchorChange,
  pitchSemitones,
  onPitchChange,
  speedFactor,
  onSpeedChange,
  volumeDb,
  onVolumeChange,
  nonverbalTarget,
  onNonverbalChange,
  vocalMode,
  onVocalModeChange,
  modelVariant,
  onModelVariantChange,
  preserveDuration,
  onPreserveDurationChange,
  preview,
  previewError,
  busy,
  activeEdit,
  onRunPatch,
  onSelectCandidate,
  onCommit,
  onUndo,
  undoDepth,
}) {
  const needsNewText = ['replace', 'insert_before', 'insert_after', 'lyric_edit'].includes(task);
  const needsAnchor = ['insert_before', 'insert_after'].includes(task);

  return (
    <aside className="panel" aria-labelledby="surgery-heading">
      <div className="panel-header">
        <h2 id="surgery-heading" className="panel-title">Surgical Controls</h2>
        {undoDepth > 0 && (
          <button type="button" className="btn" onClick={onUndo} disabled={busy}>
            Undo ({undoDepth})
          </button>
        )}
      </div>

      <div className="task-grid" role="group" aria-label="Edit operation">
        {TASKS.map((t) => (
          <button
            key={t.id}
            type="button"
            className={`task-chip ${task === t.id ? 'active' : ''}`}
            onClick={() => onTaskChange(t.id)}
            aria-pressed={task === t.id}
          >
            {t.label}
          </button>
        ))}
      </div>

      {needsNewText && (
        <div className="field-group">
          <label htmlFor="new-text-input" className="field-label">
            {task === 'lyric_edit' ? 'New Sung Lyrics' : task === 'replace' ? 'Replacement Text' : 'Text to Insert'}
          </label>
          <input
            id="new-text-input"
            className="input"
            type="text"
            value={newText}
            onChange={(e) => onNewTextChange(e.target.value)}
            placeholder={task === 'lyric_edit' ? 'like you' : 'Thursday'}
          />
        </div>
      )}

      {needsAnchor && (
        <div className="field-group">
          <label htmlFor="anchor-input" className="field-label">Anchor Word / Phrase</label>
          <input
            id="anchor-input"
            className="input"
            type="text"
            value={anchor}
            onChange={(e) => onAnchorChange(e.target.value)}
            placeholder="Auto-filled from selected span"
          />
        </div>
      )}

      {task === 'pitch' && (
        <div className="field-group">
          <label htmlFor="pitch-select" className="field-label">Pitch Shift (Semitones)</label>
          <select
            id="pitch-select"
            className="select"
            value={pitchSemitones}
            onChange={(e) => onPitchChange(Number(e.target.value))}
          >
            {[-3, -2, -1, 1, 2, 3].map((v) => (
              <option key={v} value={v}>
                {v > 0 ? `+${v}` : v} semitone{Math.abs(v) > 1 ? 's' : ''}
              </option>
            ))}
          </select>
        </div>
      )}

      {task === 'speed' && (
        <div className="field-group">
          <label htmlFor="speed-select" className="field-label">Speaking Speed</label>
          <select
            id="speed-select"
            className="select"
            value={speedFactor}
            onChange={(e) => onSpeedChange(Number(e.target.value))}
          >
            {[0.5, 0.75, 1.25, 1.5, 2.0].map((v) => (
              <option key={v} value={v}>
                {v}x
              </option>
            ))}
          </select>
        </div>
      )}

      {task === 'volume' && (
        <div className="field-group">
          <label htmlFor="volume-select" className="field-label">Volume Adjustment</label>
          <select
            id="volume-select"
            className="select"
            value={volumeDb}
            onChange={(e) => onVolumeChange(Number(e.target.value))}
          >
            {[-15, -10, -5, 5, 10, 15].map((v) => (
              <option key={v} value={v}>
                {v > 0 ? `+${v}` : v} dB
              </option>
            ))}
          </select>
        </div>
      )}

      {task === 'remove_nonverbal' && (
        <div className="field-group">
          <label htmlFor="nonverbal-select" className="field-label">Nonverbal Sound to Remove</label>
          <select
            id="nonverbal-select"
            className="select"
            value={nonverbalTarget}
            onChange={(e) => onNonverbalChange(e.target.value)}
          >
            <option value="breaths">Breaths</option>
            <option value="coughs">Coughs</option>
            <option value="laughs">Laughs</option>
            <option value="humming">Humming</option>
            <option value="sighs">Sighs</option>
          </select>
        </div>
      )}

      <div className="field-group">
        <label htmlFor="model-select" className="field-label">AuK Checkpoint</label>
        <select
          id="model-select"
          className="select"
          value={modelVariant}
          onChange={(e) => onModelVariantChange(e.target.value)}
        >
          <option value="flash">AuK-Flash (4-step default, RTX 4090)</option>
          <option value="base">AuK Base (32-step high quality)</option>
        </select>
      </div>

      <label className="switch-row" htmlFor="vocal-mode-toggle">
        <span>Vocal Mode (isolate &amp; remix accompaniment)</span>
        <input
          id="vocal-mode-toggle"
          type="checkbox"
          checked={vocalMode || task === 'lyric_edit'}
          disabled={task === 'lyric_edit'}
          onChange={(e) => onVocalModeChange(e.target.checked)}
        />
      </label>

      <label className="switch-row" htmlFor="fixed-dur-toggle">
        <span>Preserve exact file duration (podcast / video sync)</span>
        <input
          id="fixed-dur-toggle"
          type="checkbox"
          checked={preserveDuration}
          onChange={(e) => onPreserveDurationChange(e.target.checked)}
        />
      </label>

      {preview && (
        <div className="instruction-preview">
          <div style={{ marginBottom: 4, color: 'var(--text-primary)', fontWeight: 600 }}>
            Context Window ({preview.context.slice_duration.toFixed(2)}s ≤ 24.0s)
          </div>
          <div className="mono" style={{ marginBottom: 6 }}>
            [{formatTime(preview.context.slice_start)} – {formatTime(preview.context.slice_end)}] · target {preview.estimated_gen_seconds.toFixed(2)}s
          </div>
          <div className="mono" style={{ color: '#7dd3fc' }}>
            {preview.instruction}
          </div>
        </div>
      )}

      {previewError && (
        <div className="banner banner-warn" role="status" style={{ marginBottom: 10 }}>
          <span>{previewError}</span>
        </div>
      )}

      <button
        type="button"
        className="btn btn-primary"
        style={{ width: '100%', minBlockSize: 38 }}
        disabled={!hasProject || busy || Boolean(preview?.context?.needs_phrase_split)}
        onClick={onRunPatch}
      >
        {busy ? 'Running AuK Surgery (2 Takes)...' : 'Patch Selected Span (2 Takes)'}
      </button>

      {activeEdit && (
        <div style={{ marginTop: 16 }}>
          <div className="panel-header" style={{ marginBottom: 8 }}>
            <h3 className="panel-title">Ranked Candidates</h3>
            <button
              type="button"
              className="btn btn-patch"
              onClick={onCommit}
              disabled={busy}
            >
              Commit Patch
            </button>
          </div>

          {activeEdit.candidates.map((c) => {
            const isSelected = c.index === activeEdit.selected_candidate_index;
            const v = c.verification;
            const m = c.splice_metrics;
            return (
              <div key={c.index} className={`candidate-card ${isSelected ? 'active' : ''}`}>
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 4 }}>
                  <strong className="mono" style={{ fontSize: '0.84rem' }}>
                    Take #{c.index + 1} · seed {c.seed}
                  </strong>
                  <span className="status-pill mono">
                    score {(v.overall_score * 100).toFixed(0)}%
                  </span>
                </div>
                <div style={{ fontSize: '0.82rem', color: 'var(--text-muted)', marginBottom: 6 }}>
                  ASR heard: <strong style={{ color: 'var(--text-primary)' }}>&ldquo;{v.transcribed_target_text || v.transcribed_text}&rdquo;</strong>
                </div>
                <div className="mono" style={{ fontSize: '0.75rem', color: 'var(--text-dim)', marginBottom: 8 }}>
                  target WER {(v.target_wer * 100).toFixed(0)}% · LUFS {m.patch_lufs_after.toFixed(1)} (ref {m.ref_lufs.toFixed(1)}) · Δ {m.duration_delta_samples} samp
                </div>
                <button
                  type="button"
                  className={`btn ${isSelected ? 'btn-active' : ''}`}
                  style={{ width: '100%' }}
                  onClick={() => onSelectCandidate(c.index)}
                  disabled={busy}
                >
                  {isSelected ? 'Active in Track B (Auditioning)' : `Audition Take #${c.index + 1}`}
                </button>
              </div>
            );
          })}
        </div>
      )}
    </aside>
  );
}
