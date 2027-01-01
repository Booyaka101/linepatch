import React from 'react';
import { formatTime } from './TranscriptView.jsx';
import { formatOverlapSummary, getAlignerOptions, isNonContentTask } from '../alignerUtils.js';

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
  { id: 'add_nonverbal', label: 'Add Nonverbal' },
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
  removeSide,
  onRemoveSideChange,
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
  aligner,
  onAlignerChange,
  aligners,
  overlapSec,
  onOverlapSecChange,
  preserveDuration,
  onPreserveDurationChange,
  trimStartMs,
  onTrimStartChange,
  trimEndMs,
  onTrimEndChange,
  fadeMs,
  onFadeMsChange,
  eqStrength,
  onEqStrengthChange,
  onApplyResplice,
  preview,
  previewError,
  busy,
  activeEdit,
  onRunPatch,
  onBatchSplit,
  onOverlapChain,
  onSelectCandidate,
  onCommit,
  onDiscardDraft,
  onUndo,
  onRedo,
  undoDepth,
  redoDepth,
  realignOnCommit,
  onRealignOnCommitChange,
  history,
  onExportReport,
}) {
  const needsNewText = ['replace', 'insert_before', 'insert_after', 'lyric_edit'].includes(task);
  const needsAnchor = ['insert_before', 'insert_after', 'add_nonverbal'].includes(task);
  const canChainLong = Boolean(preview?.context?.needs_phrase_split) && isNonContentTask(task);
  const alignerOptions = getAlignerOptions(aligners);
  const overlapSummary = formatOverlapSummary(activeEdit?.overlap_chain);

  return (
    <aside className="panel" aria-labelledby="surgery-heading">
      <div className="panel-header">
        <h2 id="surgery-heading" className="panel-title">Surgical Controls</h2>
        <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
          {undoDepth > 0 && (
            <button type="button" className="btn" onClick={onUndo} disabled={busy} title="Undo last committed edit (Ctrl+Z)">
              Undo ({undoDepth})
            </button>
          )}
          {redoDepth > 0 && (
            <button type="button" className="btn" onClick={onRedo} disabled={busy} title="Redo last undone edit (Ctrl+Shift+Z / Ctrl+Y)">
              Redo ({redoDepth})
            </button>
          )}
        </div>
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
          <p className="task-hint" style={{ marginTop: 4, marginBottom: 0 }}>
            Scales delivery speed across the selected context. Uncheck &ldquo;Preserve exact file duration&rdquo; if total runtime should expand or shrink.
          </p>
        </div>
      )}

      {task === 'remove' && (
        <p className="task-hint">
          Removes the selected span cleanly. Leave &ldquo;Preserve exact file duration&rdquo; checked for video/podcast sync, or uncheck it to close the gap naturally.
        </p>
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

      {(task === 'remove_nonverbal' || task === 'add_nonverbal') && (
        <div className="field-group">
          <label htmlFor="nonverbal-select" className="field-label">
            {task === 'add_nonverbal' ? 'Nonverbal Sound to Insert' : 'Nonverbal Sound to Remove'}
          </label>
          <select
            id="nonverbal-select"
            className="select"
            value={nonverbalTarget}
            onChange={(e) => onNonverbalChange(e.target.value)}
          >
            <option value={task === 'add_nonverbal' ? 'breath' : 'breaths'}>Breath(s)</option>
            <option value={task === 'add_nonverbal' ? 'cough' : 'coughs'}>Cough(s)</option>
            <option value={task === 'add_nonverbal' ? 'laugh' : 'laughs'}>Laugh(s)</option>
            <option value={task === 'add_nonverbal' ? 'sigh' : 'sighs'}>Sigh(s)</option>
            <option value="humming">Humming</option>
          </select>
          {task === 'add_nonverbal' && (
            <div style={{ marginTop: 6 }}>
              <label htmlFor="nonverbal-side" className="field-label">Placement</label>
              <select
                id="nonverbal-side"
                className="select"
                value={removeSide}
                onChange={(e) => onRemoveSideChange(e.target.value)}
              >
                <option value="before">Before selected word</option>
                <option value="after">After selected word</option>
              </select>
              <p className="task-hint" style={{ marginTop: 6, marginBottom: 0 }}>
                Inserts a natural {nonverbalTarget} next to the anchor. Uncheck &ldquo;Preserve exact file duration&rdquo; when inserting into tight speech.
              </p>
            </div>
          )}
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

      <div className="field-group">
        <label htmlFor="sidebar-aligner-select" className="field-label">Aligner</label>
        <select
          id="sidebar-aligner-select"
          className="select"
          value={aligner}
          onChange={(e) => onAlignerChange(e.target.value)}
        >
          {alignerOptions.map((opt) => (
            <option key={opt.id} value={opt.id}>
              {opt.label}
            </option>
          ))}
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

      {preview && (() => {
        const exceedsWindow = preview.context.slice_duration > 24.0;
        return (
          <div className="instruction-preview">
            <div
              style={{
                marginBottom: 4,
                color: exceedsWindow ? 'var(--accent-danger)' : 'var(--text-primary)',
                fontWeight: 600,
              }}
            >
              Context Window ({preview.context.slice_duration.toFixed(2)}s {exceedsWindow ? '> 24.0s limit' : '≤ 24.0s'})
            </div>
            <div className="mono" style={{ marginBottom: 6 }}>
              [{formatTime(preview.context.slice_start)} – {formatTime(preview.context.slice_end)}] · target {preview.estimated_gen_seconds.toFixed(2)}s
            </div>
            <div className="mono instruction-code">
              {preview.instruction}
            </div>
          </div>
        );
      })()}

      {previewError && (
        <div className="banner banner-warn" role="status" style={{ marginBottom: 10 }}>
          <span>{previewError}</span>
        </div>
      )}

      {canChainLong && (
        <div className="candidate-card" style={{ marginBottom: 10 }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 8, marginBottom: 8 }}>
            <label htmlFor="sidebar-overlap-sec" className="field-label" style={{ margin: 0 }}>
              Overlap (s)
            </label>
            <input
              id="sidebar-overlap-sec"
              type="number"
              className="input mono"
              min="0.25"
              max="8"
              step="0.25"
              value={overlapSec}
              onChange={(e) => onOverlapSecChange(e.target.value === '' ? '' : Number(e.target.value))}
              style={{ width: 90, minBlockSize: 30, padding: '4px 8px' }}
            />
          </div>
          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 6 }}>
            <button
              type="button"
              className="btn"
              disabled={!hasProject || busy}
              onClick={onBatchSplit}
            >
              Batch Split (&gt;24s)
            </button>
            <button
              type="button"
              className="btn btn-primary"
              disabled={!hasProject || busy}
              onClick={onOverlapChain}
            >
              Overlap-Chain (&gt;24s)
            </button>
          </div>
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
            <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
              <button
                type="button"
                className="btn"
                onClick={onDiscardDraft}
                disabled={busy}
                title="Discard pending edit without affecting undo history"
              >
                Discard Draft
              </button>
              <button
                type="button"
                className="btn btn-patch"
                onClick={onCommit}
                disabled={busy}
              >
                Commit Patch
              </button>
            </div>
          </div>

          {activeEdit.separation_backend && (
            <div style={{ marginBottom: 8 }}>
              <span className="status-pill mono" title="Vocal separation backend used for Vocal Mode remix">
                stems: {activeEdit.separation_backend}
              </span>
            </div>
          )}

          {overlapSummary && (
            <div className="banner banner-info" role="status" style={{ marginBottom: 8, flexDirection: 'column', alignItems: 'flex-start', gap: 4 }}>
              <div className="mono" style={{ fontSize: '0.78rem', fontWeight: 600 }}>
                Overlap-Chain: {overlapSummary.numChunks} chunk{overlapSummary.numChunks === 1 ? '' : 's'}
                {overlapSummary.overlapSec ? ` · ${overlapSummary.overlapSec}s overlap` : ''}
                {' · '}
                {overlapSummary.continuous ? 'All seams continuous' : 'Seam warning'}
              </div>
              {overlapSummary.seams.length > 0 && (
                <div className="mono" style={{ fontSize: '0.73rem', color: 'var(--text-muted)' }}>
                  {overlapSummary.seams
                    .map(
                      (s) =>
                        `S${s.seam_index + 1}@${Number(s.seam_sec).toFixed(1)}s: Δ${Number(s.lufs_delta_db).toFixed(2)}dB, corr ${Number(s.phase_correlation).toFixed(2)}${s.continuity_ok ? '' : ' (check)'}`,
                    )
                    .join(' · ')}
                </div>
              )}
            </div>
          )}

          <label className="switch-row" htmlFor="realign-commit-toggle">
            <span>Re-align ASR on Commit</span>
            <input
              id="realign-commit-toggle"
              type="checkbox"
              checked={realignOnCommit}
              onChange={(e) => onRealignOnCommitChange(e.target.checked)}
            />
          </label>

          {activeEdit.candidates.map((c) => {
            const isSelected = c.index === activeEdit.selected_candidate_index;
            const v = c.verification;
            const m = c.splice_metrics;
            const gainText =
              typeof m.gain_applied_db === 'number'
                ? ` · ${m.gain_applied_db >= 0 ? '+' : ''}${m.gain_applied_db.toFixed(1)} dB`
                : '';
            const fitText = typeof m.time_fit_ratio === 'number' ? ` · fit ${m.time_fit_ratio.toFixed(2)}x` : '';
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
                  target WER {(v.target_wer * 100).toFixed(0)}% · LUFS {m.patch_lufs_after.toFixed(1)} (ref {m.ref_lufs.toFixed(1)}){gainText}{fitText} · Δ {m.duration_delta_samples} samp{m.hf_air_applied ? ' · +HF air' : ''}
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

          <div className="candidate-card" style={{ marginTop: 10 }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 8 }}>
              <strong style={{ fontSize: '0.8rem' }}>Fine-Trim &amp; Crossfade (Instant CPU)</strong>
              <button type="button" className="btn" onClick={onApplyResplice} disabled={busy}>
                Apply Trim
              </button>
            </div>
            <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 8 }}>
              <div>
                <label htmlFor="trim-start-range" className="field-label mono">Start {trimStartMs} ms</label>
                <input
                  id="trim-start-range"
                  type="range"
                  min="-80"
                  max="80"
                  step="5"
                  value={trimStartMs}
                  onChange={(e) => onTrimStartChange(Number(e.target.value))}
                  style={{ width: '100%' }}
                />
              </div>
              <div>
                <label htmlFor="trim-end-range" className="field-label mono">End {trimEndMs} ms</label>
                <input
                  id="trim-end-range"
                  type="range"
                  min="-80"
                  max="80"
                  step="5"
                  value={trimEndMs}
                  onChange={(e) => onTrimEndChange(Number(e.target.value))}
                  style={{ width: '100%' }}
                />
              </div>
              <div>
                <label htmlFor="fade-ms-range" className="field-label mono">Fade {fadeMs} ms</label>
                <input
                  id="fade-ms-range"
                  type="range"
                  min="10"
                  max="100"
                  step="5"
                  value={fadeMs}
                  onChange={(e) => onFadeMsChange(Number(e.target.value))}
                  style={{ width: '100%' }}
                />
              </div>
              <div>
                <label htmlFor="eq-strength-range" className="field-label mono">Air EQ {Math.round(eqStrength * 100)}%</label>
                <input
                  id="eq-strength-range"
                  type="range"
                  min="0"
                  max="1"
                  step="0.05"
                  value={eqStrength}
                  onChange={(e) => onEqStrengthChange(Number(e.target.value))}
                  style={{ width: '100%' }}
                />
              </div>
            </div>
          </div>
        </div>
      )}

      {history && history.length > 0 && (
        <div className="history-panel">
          <div className="panel-header" style={{ marginBottom: 6 }}>
            <h3 className="panel-title">Patch History ({history.length})</h3>
            <button
              type="button"
              className="btn"
              onClick={onExportReport}
              disabled={!hasProject || busy}
              title="Download Markdown patch report"
            >
              Export Report (.md)
            </button>
          </div>
          <ol className="history-list">
            {history.map((item, idx) => (
              <li key={item.edit_id || idx} className="history-item">
                <div style={{ display: 'flex', justifyContent: 'space-between', gap: 6 }}>
                  <strong className="mono">#{idx + 1} · {item.task}</strong>
                  <span className="mono" style={{ color: 'var(--text-dim)' }}>
                    Take #{(item.candidate_index ?? 0) + 1}
                  </span>
                </div>
                <div style={{ color: 'var(--text-muted)', marginTop: 2 }}>
                  {item.before && item.after
                    ? `"${item.before}" → "${item.after}"`
                    : item.instruction}
                </div>
                {item.overlap_chain?.active_take && (
                  <div className="mono" style={{ fontSize: '0.72rem', color: 'var(--text-dim)', marginTop: 2 }}>
                    chain: {item.overlap_chain.active_take.num_chunks} chunk(s) ·{' '}
                    {item.overlap_chain.active_take.all_seams_continuous ? 'seams continuous' : 'seam warning'}
                  </div>
                )}
              </li>
            ))}
          </ol>
        </div>
      )}
    </aside>
  );
}
