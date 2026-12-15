import React from 'react';

export function formatTime(sec) {
  if (!Number.isFinite(sec) || sec < 0) return '00:00.00';
  const mins = Math.floor(sec / 60);
  const rem = sec - mins * 60;
  return `${String(mins).padStart(2, '0')}:${rem.toFixed(2).padStart(5, '0')}`;
}

export default function TranscriptView({
  words,
  pauses,
  selection,
  contextWindow,
  currentTime,
  activeEdit,
  task,
  busy,
  onSelectWord,
  onApplySplit,
  onBatchSplit,
}) {
  if (!words || words.length === 0) {
    return (
      <section className="panel" aria-labelledby="transcript-heading">
        <div className="panel-header">
          <h2 id="transcript-heading" className="panel-title">Interactive Transcript</h2>
        </div>
        <p style={{ color: 'var(--text-muted)', margin: 0, fontSize: '0.9rem' }}>
          Load an audio or video file to generate word-level timestamps (`faster-whisper`) and pause anchors.
        </p>
      </section>
    );
  }

  const selectedCount = selection ? selection.end - selection.start + 1 : 0;
  const diffStart = activeEdit?.context?.selected_word_indices?.[0];
  const diffEnd = activeEdit?.context?.selected_word_indices?.[activeEdit?.context?.selected_word_indices?.length - 1];

  return (
    <section className="panel" aria-labelledby="transcript-heading">
      <div className="panel-header">
        <div>
          <h2 id="transcript-heading" className="panel-title">Interactive Transcript</h2>
          <span style={{ fontSize: '0.78rem', color: 'var(--text-muted)' }}>
            Click a word to select and seek; Shift+click another word to span 1-10 words.
          </span>
        </div>
        {selection && (
          <span className="status-pill mono">
            {selectedCount} {selectedCount === 1 ? 'word' : 'words'} · [{formatTime(words[selection.start]?.start)} – {formatTime(words[selection.end]?.end)}]
          </span>
        )}
      </div>

      {selectedCount > 10 && (
        <div className="banner banner-warn" role="status" style={{ marginBottom: 10 }}>
          <span>
            Selection has {selectedCount} words. AuK word surgery works cleanest on 1-10 words at a time.
          </span>
        </div>
      )}

      {contextWindow?.needs_phrase_split && contextWindow.split_suggestions?.length > 0 && (
        <div className="banner banner-error" role="alert" style={{ marginBottom: 10, flexDirection: 'column', alignItems: 'flex-start' }}>
          <strong>Selected span exceeds AuK&apos;s 24s context window ({contextWindow.span_duration.toFixed(1)}s). Pick a pause-bounded phrase split:</strong>
          <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6 }}>
            {!['replace', 'insert_before', 'insert_after', 'remove', 'lyric_edit'].includes(task) && onBatchSplit && (
              <button
                type="button"
                className="btn btn-primary"
                disabled={busy}
                onClick={onBatchSplit}
              >
                Patch All {contextWindow.split_suggestions.length} Splits Sequentially
              </button>
            )}
            {contextWindow.split_suggestions.map((chunk, i) => (
              <button
                key={`${chunk.start_word_idx}-${chunk.end_word_idx}`}
                type="button"
                className="btn"
                onClick={() => onApplySplit(chunk.start_word_idx, chunk.end_word_idx)}
              >
                Split #{i + 1} ({chunk.duration_sec.toFixed(1)}s): &ldquo;{chunk.text.slice(0, 36)}&rdquo;
              </button>
            ))}
          </div>
        </div>
      )}

      <div className="transcript-box" role="region" aria-label="Word-aligned transcript">
        {words.map((w, idx) => {
          const isSelected = selection && idx >= selection.start && idx <= selection.end;
          const isInContext =
            contextWindow &&
            w.end >= contextWindow.slice_start &&
            w.start <= contextWindow.slice_end;
          const isPlayingWord = currentTime >= w.start && currentTime <= w.end;
          const isDiffOld = activeEdit && diffStart !== undefined && idx >= diffStart && idx <= diffEnd;

          const prevWord = idx > 0 ? words[idx - 1] : null;
          const gap = prevWord ? w.start - prevWord.end : 0;

          const classes = [
            'word-pill',
            isInContext ? 'in-context' : '',
            isSelected ? 'selected' : '',
            isPlayingWord ? 'playing' : '',
            isDiffOld ? 'patched-old' : '',
          ]
            .filter(Boolean)
            .join(' ');

          return (
            <React.Fragment key={w.index}>
              {gap >= 0.14 && (
                <span className="pause-chip mono" title={`Pause ${Math.round(gap * 1000)} ms`}>
                  · {Math.round(gap * 1000)}ms ·
                </span>
              )}
              <button
                type="button"
                className={classes}
                onClick={(e) => onSelectWord(idx, e.shiftKey)}
                title={`[${formatTime(w.start)} - ${formatTime(w.end)}] conf ${(w.probability * 100).toFixed(0)}%`}
                aria-pressed={Boolean(isSelected)}
              >
                {w.text}
              </button>
              {activeEdit && diffEnd === idx && (
                <span className="word-diff-new">
                  {activeEdit.active_diff?.after || activeEdit.active_diff?.expected || '(removed)'}
                </span>
              )}
            </React.Fragment>
          );
        })}
      </div>
    </section>
  );
}
