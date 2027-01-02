import React from 'react';
import { formatTime } from './TranscriptView.jsx';
import { formatOverlapSummary, getAlignerOptions, isNonContentTask } from '../alignerUtils.js';
import { ChevronDownIcon } from './Icons.jsx';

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
  const needsSplit = Boolean(preview?.context?.needs_phrase_split);
  const canChainLong = needsSplit && isNonContentTask(task);
  const alignerOptions = getAlignerOptions(aligners);
  const overlapSummary = formatOverlapSummary(activeEdit?.overlap_chain);
  const runDisabled = !hasProject || busy || needsSplit;

  const captionText = !hasProject
    ? 'Load media to enable'
    : needsSplit
      ? 'Split span <= 24s'
      : busy
        ? 'Running...'
        : 'Ready (Ctrl+Enter)';

  return (
    <aside className="control-rail" aria-label="Surgical controls">
      <div className="rail-scroll">
        <section className="rail-sec">
          <div className="sec-head">
            <h2 className="sec-title">01 / OPERATION</h2>
            <div style={{ display: 'flex', gap: 5, flexWrap: 'wrap' }}>
              {undoDepth > 0 && (
                <button
                  type="button"
                  className="bar-btn bar-btn-compact"
                  onClick={onUndo}
                  disabled={busy}
                  title="Undo last committed edit (Ctrl+Z)"
                >
                  Undo ({undoDepth})
                </button>
              )}
              {redoDepth > 0 && (
                <button
                  type="button"
                  className="bar-btn bar-btn-compact"
                  onClick={onRedo}
                  disabled={busy}
                  title="Redo last undone edit (Ctrl+Shift+Z)"
                >
                  Redo ({redoDepth})
                </button>
              )}
            </div>
          </div>

          <div className="field-stack">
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
              <div className="field">
                <label htmlFor="new-text-input" className="field-label">
                  {task === 'lyric_edit' ? 'New Sung Lyrics' : task === 'replace' ? 'Replacement Text' : 'Text to Insert'}
                </label>
                <input
                  id="new-text-input"
                  className="text-input"
                  type="text"
                  value={newText}
                  onChange={(e) => onNewTextChange(e.target.value)}
                  placeholder={task === 'lyric_edit' ? 'like you' : 'Thursday'}
                />
              </div>
            )}

            {needsAnchor && (
              <div className="field">
                <label htmlFor="anchor-input" className="field-label">Anchor Word / Phrase</label>
                <input
                  id="anchor-input"
                  className="text-input"
                  type="text"
                  value={anchor}
                  onChange={(e) => onAnchorChange(e.target.value)}
                  placeholder="Auto-filled from selected span"
                />
              </div>
            )}

            {task === 'pitch' && (
              <div className="field">
                <label htmlFor="pitch-select" className="field-label">Pitch Shift (Semitones)</label>
                <div className="select-wrap">
                  <select
                    id="pitch-select"
                    className="custom-select"
                    value={pitchSemitones}
                    onChange={(e) => onPitchChange(Number(e.target.value))}
                  >
                    {[-3, -2, -1, 1, 2, 3].map((v) => (
                      <option key={v} value={v}>
                        {v > 0 ? `+${v}` : v} semitone{Math.abs(v) > 1 ? 's' : ''}
                      </option>
                    ))}
                  </select>
                  <ChevronDownIcon />
                </div>
              </div>
            )}

            {task === 'speed' && (
              <div className="field">
                <label htmlFor="speed-select" className="field-label">Speaking Speed</label>
                <div className="select-wrap">
                  <select
                    id="speed-select"
                    className="custom-select"
                    value={speedFactor}
                    onChange={(e) => onSpeedChange(Number(e.target.value))}
                  >
                    {[0.5, 0.75, 1.25, 1.5, 2.0].map((v) => (
                      <option key={v} value={v}>
                        {v}x
                      </option>
                    ))}
                  </select>
                  <ChevronDownIcon />
                </div>
                <p className="task-hint">
                  Scales delivery speed across the selected context. Uncheck &ldquo;Preserve exact duration&rdquo; if runtime should expand or shrink.
                </p>
              </div>
            )}

            {task === 'remove' && (
              <p className="task-hint">
                Removes the selected span cleanly. Keep &ldquo;Preserve exact duration&rdquo; enabled for video/podcast sync, or disable it to close the gap naturally.
              </p>
            )}

            {task === 'volume' && (
              <div className="field">
                <label htmlFor="volume-select" className="field-label">Volume Adjustment</label>
                <div className="select-wrap">
                  <select
                    id="volume-select"
                    className="custom-select"
                    value={volumeDb}
                    onChange={(e) => onVolumeChange(Number(e.target.value))}
                  >
                    {[-15, -10, -5, 5, 10, 15].map((v) => (
                      <option key={v} value={v}>
                        {v > 0 ? `+${v}` : v} dB
                      </option>
                    ))}
                  </select>
                  <ChevronDownIcon />
                </div>
              </div>
            )}

            {(task === 'remove_nonverbal' || task === 'add_nonverbal') && (
              <div className="field-stack">
                <div className="field">
                  <label htmlFor="nonverbal-select" className="field-label">
                    {task === 'add_nonverbal' ? 'Nonverbal Sound to Insert' : 'Nonverbal Sound to Remove'}
                  </label>
                  <div className="select-wrap">
                    <select
                      id="nonverbal-select"
                      className="custom-select"
                      value={nonverbalTarget}
                      onChange={(e) => onNonverbalChange(e.target.value)}
                    >
                      <option value={task === 'add_nonverbal' ? 'breath' : 'breaths'}>Breath(s)</option>
                      <option value={task === 'add_nonverbal' ? 'cough' : 'coughs'}>Cough(s)</option>
                      <option value={task === 'add_nonverbal' ? 'laugh' : 'laughs'}>Laugh(s)</option>
                      <option value={task === 'add_nonverbal' ? 'sigh' : 'sighs'}>Sigh(s)</option>
                      <option value="humming">Humming</option>
                    </select>
                    <ChevronDownIcon />
                  </div>
                </div>
                {task === 'add_nonverbal' && (
                  <div className="field">
                    <label htmlFor="nonverbal-side" className="field-label">Placement</label>
                    <div className="select-wrap">
                      <select
                        id="nonverbal-side"
                        className="custom-select"
                        value={removeSide}
                        onChange={(e) => onRemoveSideChange(e.target.value)}
                      >
                        <option value="before">Before selected word</option>
                        <option value="after">After selected word</option>
                      </select>
                      <ChevronDownIcon />
                    </div>
                    <p className="task-hint">
                      Inserts a natural {nonverbalTarget} next to the anchor. Uncheck &ldquo;Preserve exact duration&rdquo; for tight speech.
                    </p>
                  </div>
                )}
              </div>
            )}
          </div>
        </section>

        <section className="rail-sec">
          <div className="sec-head">
            <h2 className="sec-title">02 / ENGINE</h2>
          </div>

          <div className="field-stack">
            <div className="field">
              <span className="field-label">AuK Checkpoint</span>
              <div className="seg-bar" role="group" aria-label="AuK checkpoint">
                <button
                  type="button"
                  className={`seg-opt ${modelVariant === 'flash' ? 'active' : ''}`}
                  aria-pressed={modelVariant === 'flash'}
                  onClick={() => onModelVariantChange('flash')}
                >
                  Flash (4-step)
                </button>
                <button
                  type="button"
                  className={`seg-opt ${modelVariant === 'base' ? 'active' : ''}`}
                  aria-pressed={modelVariant === 'base'}
                  onClick={() => onModelVariantChange('base')}
                >
                  Base (32-step)
                </button>
              </div>
            </div>

            <div className="field">
              <label htmlFor="sidebar-aligner-select" className="field-label">Aligner</label>
              <div className="select-wrap">
                <select
                  id="sidebar-aligner-select"
                  className="custom-select"
                  value={aligner}
                  onChange={(e) => onAlignerChange(e.target.value)}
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

            <label
              className={`switch-row ${task === 'lyric_edit' ? 'is-disabled' : ''}`}
              htmlFor="vocal-mode-toggle"
            >
              <span className="switch-copy">
                <span className="switch-title">Vocal Mode</span>
                <span className="switch-sub">Isolate vocals and remix accompaniment</span>
              </span>
              <span className="sw-control">
                <input
                  id="vocal-mode-toggle"
                  type="checkbox"
                  className="sw-input"
                  checked={vocalMode || task === 'lyric_edit'}
                  disabled={task === 'lyric_edit'}
                  onChange={(e) => onVocalModeChange(e.target.checked)}
                />
                <span className="sw-track" aria-hidden="true"><span className="sw-thumb" /></span>
              </span>
            </label>

            <label className="switch-row" htmlFor="fixed-dur-toggle">
              <span className="switch-copy">
                <span className="switch-title">Preserve exact duration</span>
                <span className="switch-sub">Keep podcast and video sync locked</span>
              </span>
              <span className="sw-control">
                <input
                  id="fixed-dur-toggle"
                  type="checkbox"
                  className="sw-input"
                  checked={preserveDuration}
                  onChange={(e) => onPreserveDurationChange(e.target.checked)}
                />
                <span className="sw-track" aria-hidden="true"><span className="sw-thumb" /></span>
              </span>
            </label>
          </div>
        </section>

        {(preview || previewError || canChainLong) && (
          <section className="rail-sec">
            <div className="sec-head">
              <h2 className="sec-title">03 / CONTEXT</h2>
              {preview && (
                <span className={`status-pill mono ${preview.context.slice_duration > 24.0 ? 'status-err' : 'status-info'}`}>
                  {preview.context.slice_duration.toFixed(2)}s / 24s
                </span>
              )}
            </div>

            <div className="field-stack">
              {preview && (() => {
                const exceedsWindow = preview.context.slice_duration > 24.0;
                return (
                  <div className={`context-card ${exceedsWindow ? 'is-over' : ''}`}>
                    <div className="context-meta">
                      Context Window ({preview.context.slice_duration.toFixed(2)}s {exceedsWindow ? '> 24.0s limit' : '<= 24.0s'})
                    </div>
                    <div className="mono">
                      [{formatTime(preview.context.slice_start)} - {formatTime(preview.context.slice_end)}] · target {preview.estimated_gen_seconds.toFixed(2)}s
                    </div>
                    {preview.instruction && (
                      <code className="mono context-code">{preview.instruction}</code>
                    )}
                  </div>
                );
              })()}

              {previewError && (
                <div className="inline-alert alert-warn" role="status">
                  <span>{previewError}</span>
                </div>
              )}

              {canChainLong && (
                <div className="trim-card" style={{ marginTop: 0 }}>
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 8, marginBottom: 8 }}>
                    <label htmlFor="sidebar-overlap-sec" className="field-label" style={{ margin: 0 }}>
                      Overlap (s)
                    </label>
                    <input
                      id="sidebar-overlap-sec"
                      type="number"
                      className="text-input text-input-mono"
                      min="0.25"
                      max="8"
                      step="0.25"
                      value={overlapSec}
                      onChange={(e) => onOverlapSecChange(e.target.value === '' ? '' : Number(e.target.value))}
                      style={{ width: 88, minHeight: 28, padding: '3px 8px' }}
                    />
                  </div>
                  <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 6 }}>
                    <button
                      type="button"
                      className="bar-btn"
                      disabled={!hasProject || busy}
                      onClick={onBatchSplit}
                    >
                      Batch Split (&gt;24s)
                    </button>
                    <button
                      type="button"
                      className="bar-btn bar-btn-primary"
                      disabled={!hasProject || busy}
                      onClick={onOverlapChain}
                    >
                      Overlap-Chain
                    </button>
                  </div>
                </div>
              )}
            </div>
          </section>
        )}

        {activeEdit && (
          <section className="rail-sec">
            <div className="sec-head">
              <h2 className="sec-title">04 / CANDIDATES &amp; TRIM</h2>
              <div style={{ display: 'flex', gap: 5 }}>
                <button
                  type="button"
                  className="bar-btn bar-btn-compact"
                  onClick={onDiscardDraft}
                  disabled={busy}
                  title="Discard pending edit without affecting undo history"
                >
                  Discard
                </button>
                <button
                  type="button"
                  className="bar-btn bar-btn-forest bar-btn-compact"
                  onClick={onCommit}
                  disabled={busy}
                >
                  Commit Patch
                </button>
              </div>
            </div>

            <div className="field-stack">
              {activeEdit.separation_backend && (
                <div>
                  <span className="status-pill mono" title="Vocal separation backend used for Vocal Mode remix">
                    stems: {activeEdit.separation_backend}
                  </span>
                </div>
              )}

              {overlapSummary && (
                <div className="inline-alert alert-info" role="status" style={{ flexDirection: 'column', alignItems: 'flex-start', gap: 3 }}>
                  <div className="mono" style={{ fontSize: 11, fontWeight: 600 }}>
                    Overlap-Chain: {overlapSummary.numChunks} chunk{overlapSummary.numChunks === 1 ? '' : 's'}
                    {overlapSummary.overlapSec ? ` · ${overlapSummary.overlapSec}s overlap` : ''}
                    {' · '}
                    {overlapSummary.continuous ? 'All seams continuous' : 'Seam warning'}
                  </div>
                  {overlapSummary.seams.length > 0 && (
                    <div className="mono" style={{ fontSize: 10.5, color: 'var(--ink-2)' }}>
                      {overlapSummary.seams
                        .map(
                          (s) =>
                            `S${s.seam_index + 1}@${Number(s.seam_sec).toFixed(1)}s: delta ${Number(s.lufs_delta_db).toFixed(2)}dB, corr ${Number(s.phase_correlation).toFixed(2)}${s.continuity_ok ? '' : ' (check)'}`,
                        )
                        .join(' · ')}
                    </div>
                  )}
                </div>
              )}

              <label className="switch-row" htmlFor="realign-commit-toggle">
                <span className="switch-copy">
                  <span className="switch-title">Re-align ASR on Commit</span>
                </span>
                <span className="sw-control sw-compact">
                  <input
                    id="realign-commit-toggle"
                    type="checkbox"
                    className="sw-input"
                    checked={realignOnCommit}
                    onChange={(e) => onRealignOnCommitChange(e.target.checked)}
                  />
                  <span className="sw-track" aria-hidden="true"><span className="sw-thumb" /></span>
                </span>
              </label>

              <div>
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
                        <strong className="mono" style={{ fontSize: 12 }}>
                          Take #{c.index + 1} · seed {c.seed}
                        </strong>
                        <span className={`status-pill mono ${isSelected ? 'status-ok' : ''}`}>
                          score {(v.overall_score * 100).toFixed(0)}%
                        </span>
                      </div>
                      <div style={{ fontSize: 11.5, color: 'var(--ink-2)', marginBottom: 5 }}>
                        ASR heard: <strong style={{ color: 'var(--ink)' }}>&ldquo;{v.transcribed_target_text || v.transcribed_text}&rdquo;</strong>
                      </div>
                      <div className="mono" style={{ fontSize: 10.5, color: 'var(--ink-3)', marginBottom: 8 }}>
                        target WER {(v.target_wer * 100).toFixed(0)}% · LUFS {m.patch_lufs_after.toFixed(1)} (ref {m.ref_lufs.toFixed(1)}){gainText}{fitText} · delta {m.duration_delta_samples} samp{m.hf_air_applied ? ' · +HF air' : ''}
                      </div>
                      <button
                        type="button"
                        className={`bar-btn ${isSelected ? 'is-active' : ''}`}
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

              <div className="trim-card">
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 8 }}>
                  <span className="field-label" style={{ margin: 0 }}>Fine-Trim &amp; Crossfade (CPU)</span>
                  <button type="button" className="bar-btn bar-btn-compact" onClick={onApplyResplice} disabled={busy}>
                    Apply Trim
                  </button>
                </div>
                <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 9 }}>
                  <div>
                    <label htmlFor="trim-start-range" className="field-label mono">Start {trimStartMs} ms</label>
                    <input
                      id="trim-start-range"
                      className="range-input"
                      type="range"
                      min="-80"
                      max="80"
                      step="5"
                      value={trimStartMs}
                      onChange={(e) => onTrimStartChange(Number(e.target.value))}
                    />
                  </div>
                  <div>
                    <label htmlFor="trim-end-range" className="field-label mono">End {trimEndMs} ms</label>
                    <input
                      id="trim-end-range"
                      className="range-input"
                      type="range"
                      min="-80"
                      max="80"
                      step="5"
                      value={trimEndMs}
                      onChange={(e) => onTrimEndChange(Number(e.target.value))}
                    />
                  </div>
                  <div>
                    <label htmlFor="fade-ms-range" className="field-label mono">Fade {fadeMs} ms</label>
                    <input
                      id="fade-ms-range"
                      className="range-input"
                      type="range"
                      min="10"
                      max="100"
                      step="5"
                      value={fadeMs}
                      onChange={(e) => onFadeMsChange(Number(e.target.value))}
                    />
                  </div>
                  <div>
                    <label htmlFor="eq-strength-range" className="field-label mono">Air EQ {Math.round(eqStrength * 100)}%</label>
                    <input
                      id="eq-strength-range"
                      className="range-input"
                      type="range"
                      min="0"
                      max="1"
                      step="0.05"
                      value={eqStrength}
                      onChange={(e) => onEqStrengthChange(Number(e.target.value))}
                    />
                  </div>
                </div>
              </div>
            </div>
          </section>
        )}

        {history && history.length > 0 && (
          <section className="rail-sec">
            <div className="sec-head">
              <h2 className="sec-title">05 / HISTORY ({history.length})</h2>
              <button
                type="button"
                className="bar-btn bar-btn-compact"
                onClick={onExportReport}
                disabled={!hasProject || busy}
                title="Download Markdown patch report"
              >
                Report (.md)
              </button>
            </div>
            <ol className="history-list">
              {history.map((item, idx) => (
                <li key={item.edit_id || idx} className="history-item">
                  <div style={{ display: 'flex', justifyContent: 'space-between', gap: 6 }}>
                    <strong className="mono">#{idx + 1} · {item.task}</strong>
                    <span className="mono" style={{ color: 'var(--ink-3)' }}>
                      Take #{(item.candidate_index ?? 0) + 1}
                    </span>
                  </div>
                  <div style={{ color: 'var(--ink-2)', marginTop: 2 }}>
                    {item.before && item.after
                      ? `"${item.before}" -> "${item.after}"`
                      : item.instruction}
                  </div>
                  {item.overlap_chain?.active_take && (
                    <div className="mono" style={{ fontSize: 10.5, color: 'var(--ink-3)', marginTop: 2 }}>
                      chain: {item.overlap_chain.active_take.num_chunks} chunk(s) ·{' '}
                      {item.overlap_chain.active_take.all_seams_continuous ? 'seams continuous' : 'seam warning'}
                    </div>
                  )}
                </li>
              ))}
            </ol>
          </section>
        )}
      </div>

      <div className="rail-footer">
        <button
          type="button"
          className="cta-btn"
          title="Run AuK surgery on selected span (Ctrl+Enter)"
          disabled={runDisabled}
          onClick={onRunPatch}
        >
          {busy ? 'Running AuK Surgery (2 Takes)...' : 'Patch Selected Span (2 Takes)'}
        </button>
        <div className="rail-caption">
          <span>Booyaka101 · 100% local</span>
          <span>{captionText}</span>
        </div>
      </div>
    </aside>
  );
}
