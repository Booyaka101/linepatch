/**
 * Synchronized dual-buffer WebAudio engine for instant click-free A/B comparison
 * and zero-latency preloaded candidate take switching.
 */
export class ABPlaybackEngine {
  constructor() {
    this.ctx = null;
    this.bufferA = null;
    this.bufferB = null;
    this.candidateBuffers = new Map();
    this._candidateEpoch = 0;

    this.sourceA = null;
    this.sourceB = null;
    this.gainA = null;
    this.gainB = null;

    this.activeTrack = 'A';
    this.isPlaying = false;
    this.startCtxTime = 0;
    this.startOffset = 0;
    this.duration = 0;

    this.loopEnabled = false;
    this.loopStart = 0;
    this.loopEnd = 0;

    this._raf = null;
    this._onTime = null;
    this._onState = null;
  }

  _ensureCtx() {
    if (!this.ctx) {
      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      this.ctx = new AudioCtx();
    }
    return this.ctx;
  }

  _recomputeDuration() {
    const durA = this.bufferA ? this.bufferA.duration : 0;
    const durB = this.bufferB ? this.bufferB.duration : 0;
    this.duration = Math.max(durA, durB);
  }

  async _fetchAndDecode(url) {
    const ctx = this._ensureCtx();
    const res = await fetch(url);
    if (!res.ok) {
      throw new Error(`Failed loading audio stream (${res.status})`);
    }
    const arr = await res.arrayBuffer();
    return ctx.decodeAudioData(arr);
  }

  async loadTrack(which, url) {
    const decoded = await this._fetchAndDecode(url);
    if (which === 'A') {
      this.bufferA = decoded;
    } else {
      this.bufferB = decoded;
    }
    this._recomputeDuration();
    return decoded.duration;
  }

  clearCandidateBuffers() {
    this._candidateEpoch += 1;
    this.candidateBuffers.clear();
  }

  async loadCandidateBuffer(idx, url) {
    const epoch = this._candidateEpoch;
    const decoded = await this._fetchAndDecode(url);
    if (epoch !== this._candidateEpoch) {
      return null;
    }
    this.candidateBuffers.set(idx, decoded);
    return decoded;
  }

  activateCandidateBuffer(idx, { switchTrack = true } = {}) {
    const buf = this.candidateBuffers.get(idx);
    if (!buf) return false;
    const wasPlaying = this.isPlaying;
    const resumeAt = wasPlaying ? this.getCurrentTime() : this.startOffset;
    this.bufferB = buf;
    this._recomputeDuration();
    if (switchTrack) {
      this.activeTrack = 'B';
    }
    if (wasPlaying) {
      this.play(resumeAt);
    } else {
      this.startOffset = Math.max(0, Math.min(this.duration, this.startOffset));
      this._emitTime(this.startOffset);
      this._emitState();
    }
    return true;
  }

  setLoopWindow(enabled, startSec, endSec) {
    const nextEnabled = Boolean(enabled);
    const nextStart = Math.max(0, startSec || 0);
    const nextEnd = Math.max(nextStart + 0.05, endSec || this.duration || 0.05);
    if (
      this.loopEnabled === nextEnabled &&
      Math.abs(this.loopStart - nextStart) < 1e-4 &&
      Math.abs(this.loopEnd - nextEnd) < 1e-4
    ) {
      return;
    }
    this.loopEnabled = nextEnabled;
    this.loopStart = nextStart;
    this.loopEnd = nextEnd;
    if (this.isPlaying) {
      const cur = this.getCurrentTime();
      this.play(cur);
    }
  }

  getCurrentTime() {
    if (!this.isPlaying || !this.ctx) {
      return this.startOffset;
    }
    const elapsed = Math.max(0, this.ctx.currentTime - this.startCtxTime);
    let t = this.startOffset + elapsed;
    if (this.loopEnabled && this.loopEnd > this.loopStart) {
      const span = this.loopEnd - this.loopStart;
      if (t >= this.loopEnd) {
        t = this.loopStart + ((t - this.loopStart) % span);
      }
    } else if (t >= this.duration) {
      return this.duration;
    }
    return t;
  }

  setActiveTrack(track) {
    const next = track === 'B' && this.bufferB ? 'B' : 'A';
    this.activeTrack = next;
    if (this.ctx && this.gainA && this.gainB) {
      const now = this.ctx.currentTime;
      this.gainA.gain.cancelScheduledValues(now);
      this.gainB.gain.cancelScheduledValues(now);
      this.gainA.gain.setValueAtTime(this.gainA.gain.value, now);
      this.gainB.gain.setValueAtTime(this.gainB.gain.value, now);
      this.gainA.gain.linearRampToValueAtTime(next === 'A' ? 1.0 : 0.0, now + 0.008);
      this.gainB.gain.linearRampToValueAtTime(next === 'B' ? 1.0 : 0.0, now + 0.008);
    }
    this._emitState();
    return next;
  }

  toggleAB() {
    return this.setActiveTrack(this.activeTrack === 'A' ? 'B' : 'A');
  }

  _stopSources({ immediate = false } = {}) {
    if (this._raf) {
      cancelAnimationFrame(this._raf);
      this._raf = null;
    }
    const ctx = this.ctx;
    const sources = [this.sourceA, this.sourceB];
    const gains = [this.gainA, this.gainB];
    this.sourceA = null;
    this.sourceB = null;
    this.gainA = null;
    this.gainB = null;

    if (!immediate && ctx && ctx.state === 'running') {
      const now = ctx.currentTime;
      for (const g of gains) {
        if (g) {
          try {
            g.gain.cancelScheduledValues(now);
            g.gain.setValueAtTime(g.gain.value, now);
            g.gain.linearRampToValueAtTime(0.0, now + 0.004);
          } catch {
            // ignore ramp errors on closing context
          }
        }
      }
      for (const s of sources) {
        if (s) {
          try {
            s.onended = null;
            s.stop(now + 0.005);
          } catch {
            // ignore already stopped nodes
          }
        }
      }
      setTimeout(() => {
        for (const node of [...sources, ...gains]) {
          if (node) {
            try {
              node.disconnect();
            } catch {
              // ignore
            }
          }
        }
      }, 20);
      return;
    }

    for (const s of sources) {
      if (s) {
        try {
          s.onended = null;
          s.stop();
          s.disconnect();
        } catch {
          // ignore already stopped nodes
        }
      }
    }
    for (const g of gains) {
      if (g) {
        try {
          g.disconnect();
        } catch {
          // ignore
        }
      }
    }
  }

  async play(offsetSec = this.startOffset) {
    if (!this.bufferA) return;
    const ctx = this._ensureCtx();
    if (ctx.state === 'suspended') {
      await ctx.resume();
    }
    this._stopSources();
    this._recomputeDuration();
    if (this.duration <= 0) return;

    const maxStart = Math.max(0, this.duration - 0.01);
    const clamped = Math.max(0, Math.min(maxStart, offsetSec));
    const hasValidLoop = this.loopEnabled && this.loopEnd > this.loopStart + 0.02;
    const startAt = hasValidLoop && (clamped < this.loopStart || clamped >= this.loopEnd)
      ? Math.min(this.loopStart, maxStart)
      : clamped;

    const gainA = ctx.createGain();
    const gainB = ctx.createGain();
    const now = ctx.currentTime + 0.01;
    const targetA = this.activeTrack === 'A' ? 1.0 : 0.0;
    const targetB = this.activeTrack === 'B' && this.bufferB ? 1.0 : 0.0;

    // 5ms micro-ramp prevents click/pop on play, seek, and loop boundary resets.
    gainA.gain.setValueAtTime(0.0, now);
    gainB.gain.setValueAtTime(0.0, now);
    gainA.gain.linearRampToValueAtTime(targetA, now + 0.005);
    gainB.gain.linearRampToValueAtTime(targetB, now + 0.005);
    gainA.connect(ctx.destination);
    gainB.connect(ctx.destination);
    this.gainA = gainA;
    this.gainB = gainB;

    const makeSource = (buf, gainNode) => {
      const src = ctx.createBufferSource();
      src.buffer = buf;
      if (hasValidLoop && buf.duration > 0.05) {
        const ls = Math.max(0, Math.min(this.loopStart, buf.duration - 0.05));
        const le = Math.max(ls + 0.02, Math.min(buf.duration, this.loopEnd));
        src.loop = true;
        src.loopStart = ls;
        src.loopEnd = le;
      }
      src.connect(gainNode);
      return src;
    };

    const startAAllowed = hasValidLoop || startAt < this.bufferA.duration - 0.005;
    this.sourceA = startAAllowed ? makeSource(this.bufferA, gainA) : null;

    const canPlayB = Boolean(
      this.bufferB && (hasValidLoop || startAt < this.bufferB.duration - 0.005),
    );
    this.sourceB = canPlayB ? makeSource(this.bufferB, gainB) : null;

    this.startCtxTime = now;
    this.startOffset = startAt;
    this.isPlaying = true;

    const longestSrc =
      this.sourceB && (!this.sourceA || this.bufferB.duration > this.bufferA.duration)
        ? this.sourceB
        : this.sourceA;

    if (longestSrc) {
      longestSrc.onended = () => {
        if (this.isPlaying && !hasValidLoop) {
          this.isPlaying = false;
          this.startOffset = 0;
          this._stopSources({ immediate: true });
          this._emitTime(0);
          this._emitState();
        }
      };
    }

    if (this.sourceA) {
      const offsetA = Math.min(startAt, Math.max(0, this.bufferA.duration - 0.01));
      this.sourceA.start(now, offsetA);
    }
    if (this.sourceB) {
      const offsetB = Math.min(startAt, Math.max(0, this.bufferB.duration - 0.01));
      this.sourceB.start(now, offsetB);
    }
    this._emitState();
    this._tick();
  }

  pause() {
    if (!this.isPlaying) return;
    this.startOffset = this.getCurrentTime();
    this.isPlaying = false;
    this._stopSources();
    this._emitTime(this.startOffset);
    this._emitState();
  }

  seek(timeSec) {
    const t = Math.max(0, Math.min(this.duration, timeSec));
    this.startOffset = t;
    if (this.isPlaying) {
      this.play(t);
    } else {
      this._emitTime(t);
    }
  }

  _tick = () => {
    if (!this.isPlaying) return;
    this._emitTime(this.getCurrentTime());
    this._raf = requestAnimationFrame(this._tick);
  };

  subscribe(onTime, onState) {
    this._onTime = onTime;
    this._onState = onState;
  }

  _emitTime(t) {
    if (this._onTime) this._onTime(t);
  }

  _emitState() {
    if (this._onState) {
      this._onState({ isPlaying: this.isPlaying, activeTrack: this.activeTrack });
    }
  }

  dispose() {
    this._stopSources({ immediate: true });
    this.clearCandidateBuffers();
    if (this.ctx) {
      this.ctx.close().catch(() => {});
      this.ctx = null;
    }
  }
}
