import React, { useEffect, useMemo, useRef, useState } from 'react';
import { isNonContentTask } from '../alignerUtils.js';
import { SearchIcon } from './Icons.jsx';

export function formatTime(sec) {
  if (!Number.isFinite(sec) || sec < 0) return '00:00.00';
  const mins = Math.floor(sec / 60);
  const rem = sec - mins * 60;
  return `${String(mins).padStart(2, '0')}:${rem.toFixed(2).padStart(5, '0')}`;
}

export default function TranscriptView({
  words,
  selection,
  contextWindow,
  currentTime,
  activeEdit,
  task,
  busy,
  onSelectWord,
  onApplySplit,
  onBatchSplit,
  onOverlapChain,
  overlapSec,
  onOverlapSecChange,
}) {
  const [searchQuery, setSearchQuery] = useState('');
  const [followPlayhead, setFollowPlayhead] = useState(true);
  const [matchCursor, setMatchCursor] = useState(0);

  const transcriptBoxRef = useRef(null);
  const wordRefs = useRef(new Map());
  const lastScrolledIdxRef = useRef(-1);

  const normalizedQuery = searchQuery.trim().toLowerCase();

  const matchingIndices = useMemo(() => {
    if (!normalizedQuery || !words?.length) return [];
    const hits = [];
    for (let i = 0; i < words.length; i += 1) {
      if (words[i].text.toLowerCase().includes(normalizedQuery)) {
        hits.push(i);
      }
    }
    return hits;
  }, [words, normalizedQuery]);

  const matchSet = useMemo(() => new Set(matchingIndices), [matchingIndices]);

  const playingIdx = useMemo(() => {
    if (!words?.length) return -1;
    for (let i = 0; i < words.length; i += 1) {
      if (currentTime >= words[i].start && currentTime <= words[i].end) {
        return i;
      }
    }
    return -1;
  }, [words, currentTime]);

  const scrollWordIntoBox = (wordIdx) => {
    const box = transcriptBoxRef.current;
    const el = wordRefs.current.get(wordIdx);
    if (!box || !el) return;
    const boxRect = box.getBoundingClientRect();
    const elRect = el.getBoundingClientRect();
    const margin = 26;
    if (elRect.top < boxRect.top + margin || elRect.bottom > boxRect.bottom - margin) {
      const targetTop = el.offsetTop - box.clientHeight / 2 + el.offsetHeight / 2;
      box.scrollTo({ top: Math.max(0, targetTop), behavior: 'smooth' });
    }
  };

  useEffect(() => {
    if (!followPlayhead || playingIdx < 0) return;
    if (lastScrolledIdxRef.current === playingIdx) return;
    lastScrolledIdxRef.current = playingIdx;
    scrollWordIntoBox(playingIdx);
  }, [followPlayhead, playingIdx]);

  useEffect(() => {
    setMatchCursor(0);
    if (matchingIndices.length > 0) {
      scrollWordIntoBox(matchingIndices[0]);
    }
  }, [normalizedQuery, matchingIndices]);

  const jumpMatch = (step) => {
    if (!matchingIndices.length) return;
    const nextCursor = (matchCursor + step + matchingIndices.length) % matchingIndices.length;
    setMatchCursor(nextCursor);
    scrollWordIntoBox(matchingIndices[nextCursor]);
  };

  if (!words || words.length === 0) {
    return (
      <section className="transcript-stage" aria-labelledby="transcript-heading">
        <div className="transcript-head">
          <h2 id="transcript-heading" className="sec-title">01 / TRANSCRIPT</h2>
        </div>
        <div className="transcript-box">
          <p style={{ color: 'var(--ink-3)', margin: 0, fontSize: 12.5 }}>
            No word timestamps aligned yet. Load an audio or video file to generate word-level timings and pause anchors.
          </p>
        </div>
      </section>
    );
  }

  const selectedCount = selection ? selection.end - selection.start + 1 : 0;
  const diffStart = activeEdit?.context?.selected_word_indices?.[0];
  const diffEnd = activeEdit?.context?.selected_word_indices?.[activeEdit?.context?.selected_word_indices?.length - 1];

  return (
    <section className="transcript-stage" aria-labelledby="transcript-heading">
      <div className="transcript-head">
        <div className="transcript-head-left">
          <h2 id="transcript-heading" className="sec-title">01 / TRANSCRIPT</h2>
          <span className="field-hint">Click a word to select and seek; Shift+click to span 1-10 words</span>
        </div>
        {selection && (
          <span className="status-pill mono">
            {selectedCount} {selectedCount === 1 ? 'word' : 'words'} · [{formatTime(words[selection.start]?.start)} - {formatTime(words[selection.end]?.end)}]
          </span>
        )}
      </div>

      <div className="transcript-toolbar">
        <div className="transcript-search-group">
          <div className="search-wrap">
            <span className="search-wrap-icon"><SearchIcon /></span>
            <input
              id="transcript-search-input"
              type="search"
              className="search-input"
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === 'Enter' && matchingIndices.length > 0) {
                  e.preventDefault();
                  jumpMatch(e.shiftKey ? -1 : 1);
                }
              }}
              placeholder="Search transcript... (/)"
              aria-label="Search transcript words"
            />
          </div>
          {normalizedQuery && (
            <>
              <span className="field-hint">
                {matchingIndices.length > 0
                  ? `${matchCursor + 1}/${matchingIndices.length}`
                  : '0 matches'}
              </span>
              {matchingIndices.length > 1 && (
                <>
                  <button type="button" className="bar-btn bar-btn-compact" onClick={() => jumpMatch(-1)} aria-label="Previous search match">
                    Prev
                  </button>
                  <button type="button" className="bar-btn bar-btn-compact" onClick={() => jumpMatch(1)} aria-label="Next search match">
                    Next
                  </button>
                </>
              )}
              <button type="button" className="bar-btn bar-btn-compact" onClick={() => setSearchQuery('')} aria-label="Clear search">
                Clear
              </button>
            </>
          )}
        </div>

        <label className="toggle-chip" htmlFor="follow-playhead-toggle">
          <span className="sw-control sw-compact">
            <input
              id="follow-playhead-toggle"
              type="checkbox"
              className="sw-input"
              checked={followPlayhead}
              onChange={(e) => setFollowPlayhead(e.target.checked)}
            />
            <span className="sw-track" aria-hidden="true"><span className="sw-thumb" /></span>
          </span>
          <span>Follow playhead</span>
        </label>
      </div>

      {selectedCount > 10 && (
        <div className="inline-alert alert-warn" role="status" style={{ marginBottom: 8 }}>
          <span>
            Selection has {selectedCount} words. AuK word surgery works cleanest on 1-10 words at a time.
          </span>
        </div>
      )}

      {contextWindow?.needs_phrase_split && contextWindow.split_suggestions?.length > 0 && (
        <div className="inline-alert" role="alert" style={{ marginBottom: 8, flexDirection: 'column', alignItems: 'flex-start', gap: 7 }}>
          <strong style={{ fontSize: 12 }}>
            Selected span exceeds AuK&apos;s 24s context window ({contextWindow.span_duration.toFixed(1)}s). Pick a pause-bounded phrase split:
          </strong>
          <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6, alignItems: 'center' }}>
            {isNonContentTask(task) && (
              <>
                {onBatchSplit && (
                  <button
                    type="button"
                    className="bar-btn bar-btn-compact"
                    disabled={busy}
                    onClick={onBatchSplit}
                  >
                    Batch Split (&gt;24s)
                  </button>
                )}
                {onOverlapChain && (
                  <>
                    <button
                      type="button"
                      className="bar-btn bar-btn-primary bar-btn-compact"
                      disabled={busy}
                      onClick={onOverlapChain}
                    >
                      Overlap-Chain (&gt;24s)
                    </button>
                    <label style={{ display: 'inline-flex', alignItems: 'center', gap: 4, fontSize: 11.5 }}>
                      <span>Overlap</span>
                      <input
                        aria-label="Overlap chain seconds"
                        type="number"
                        className="text-input text-input-mono"
                        min="0.25"
                        max="8"
                        step="0.25"
                        value={overlapSec}
                        onChange={(e) => onOverlapSecChange?.(e.target.value === '' ? '' : Number(e.target.value))}
                        style={{ width: 64, minHeight: 24, padding: '2px 6px' }}
                      />
                      <span>s</span>
                    </label>
                  </>
                )}
              </>
            )}
            {contextWindow.split_suggestions.map((chunk, i) => (
              <button
                key={`${chunk.start_word_idx}-${chunk.end_word_idx}`}
                type="button"
                className="bar-btn bar-btn-compact"
                onClick={() => onApplySplit(chunk.start_word_idx, chunk.end_word_idx)}
              >
                Split #{i + 1} ({chunk.duration_sec.toFixed(1)}s): &ldquo;{chunk.text.slice(0, 36)}&rdquo;
              </button>
            ))}
          </div>
        </div>
      )}

      <div ref={transcriptBoxRef} className="transcript-box" role="region" aria-label="Word-aligned transcript">
        {words.map((w, idx) => {
          const isSelected = selection && idx >= selection.start && idx <= selection.end;
          const isInContext =
            contextWindow &&
            w.end >= contextWindow.slice_start &&
            w.start <= contextWindow.slice_end;
          const isPlayingWord = idx === playingIdx;
          const isDiffOld = activeEdit && diffStart !== undefined && idx >= diffStart && idx <= diffEnd;
          const isMatch = normalizedQuery ? matchSet.has(idx) : false;
          const isDimmed = Boolean(normalizedQuery && !isMatch);

          const prevWord = idx > 0 ? words[idx - 1] : null;
          const gap = prevWord ? w.start - prevWord.end : 0;

          const classes = [
            'word-pill',
            isInContext ? 'in-context' : '',
            isSelected ? 'selected' : '',
            isPlayingWord ? 'playing' : '',
            isMatch ? 'search-match' : '',
            isDimmed ? 'search-dim' : '',
            isDiffOld ? 'patched-old' : '',
          ]
            .filter(Boolean)
            .join(' ');

          return (
            <React.Fragment key={w.index}>
              {gap >= 0.14 && (
                <span className="pause-chip mono" title={`Pause ${Math.round(gap * 1000)} ms`}>
                  {Math.round(gap * 1000)}ms
                </span>
              )}
              <button
                ref={(node) => {
                  if (node) wordRefs.current.set(idx, node);
                  else wordRefs.current.delete(idx);
                }}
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
