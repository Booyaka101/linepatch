export const CONTENT_TASKS = new Set([
  'replace',
  'insert_before',
  'insert_after',
  'remove',
  'lyric_edit',
]);

const DEFAULT_ALIGNERS = [
  { id: 'none', label: 'None (faster-whisper)', installed: true },
  { id: 'qwen3', label: 'Qwen3 (Apache-2.0)', installed: null, extra: 'linepatch[qwen3]' },
  { id: 'whisperx', label: 'WhisperX', installed: null, extra: 'linepatch[whisperx]' },
];

export function getAlignerOptions(healthAligners) {
  const source = Array.isArray(healthAligners) && healthAligners.length > 0
    ? healthAligners
    : DEFAULT_ALIGNERS;
  return source.map((item) => {
    const suffix = item.installed === false ? ' (not installed)' : '';
    return {
      id: item.id,
      label: `${item.label}${suffix}`,
      installed: item.installed,
      extra: item.extra || null,
    };
  });
}

export function isNonContentTask(task) {
  return !CONTENT_TASKS.has(task);
}

export function formatOverlapSummary(overlapChain) {
  const active = overlapChain?.active_take;
  if (!active) return null;
  const numChunks = active.num_chunks ?? active.chunks?.length ?? 1;
  const continuous = active.all_seams_continuous !== false;
  const overlapSec = typeof overlapChain.overlap_sec === 'number'
    ? overlapChain.overlap_sec.toFixed(2)
    : null;
  const seams = Array.isArray(active.seams) ? active.seams : [];
  return {
    numChunks,
    continuous,
    overlapSec,
    seams,
  };
}
