/**
 * Synchronized dual-buffer WebAudio engine for instant click-free A/B comparison.
 */
export class ABPlaybackEngine {
  constructor() {
    this.ctx = null;
    this.bufferA = null;
    this.bufferB = null;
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

  async loadTrack(which, url) {
    const ctx = this._ensureCtx();
    const res = await fetch(url);
    if (!res.ok) {
      throw new Error(`Failed loading audio stream (${res.status})`);
    }
    const arr = await res.arrayBuffer();
    const decoded = await ctx.decodeAudioData(arr);
    if (which === 'A') {
      this.bufferA = decoded;
      this.duration = decoded.duration;
    } else {
      this.bufferB = decoded;
      this.duration = Math.max(this.duration, decoded.duration);
    }
    return decoded.duration;
  }

  setLoopWindow(enabled, startSec, endSec) {
    this.loopEnabled = Boolean(enabled);
    this.loopStart = Math.max(0, startSec || 0);
    this.loopEnd = Math.max(this.loopStart + 0.05, endSec || this.duration);
    if (this.isPlaying) {
      const cur = this.getCurrentTime();
      this.play(cur);
    }
  }

  getCurrentTime() {
    if (!this.isPlaying || !this.ctx) {
      return this.startOffset;
    }
    const elapsed = this.ctx.currentTime - this.startCtxTime;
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

  _stopSources() {
    if (this._raf) {
      cancelAnimationFrame(this._raf);
      this._raf = null;
    }
    for (const s of [this.sourceA, this.sourceB]) {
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
    this.sourceA = null;
    this.sourceB = null;
  }

  async play(offsetSec = this.startOffset) {
    if (!this.bufferA) return;
    const ctx = this._ensureCtx();
    if (ctx.state === 'suspended') {
      await ctx.resume();
    }
    this._stopSources();

    const clamped = Math.max(0, Math.min(this.duration - 0.01, offsetSec));
    const startAt = this.loopEnabled && (clamped < this.loopStart || clamped >= this.loopEnd)
      ? this.loopStart
      : clamped;

    this.gainA = ctx.createGain();
    this.gainB = ctx.createGain();
    this.gainA.gain.value = this.activeTrack === 'A' ? 1.0 : 0.0;
    this.gainB.gain.value = this.activeTrack === 'B' && this.bufferB ? 1.0 : 0.0;
    this.gainA.connect(ctx.destination);
    this.gainB.connect(ctx.destination);

    const makeSource = (buf, gainNode) => {
      const src = ctx.createBufferSource();
      src.buffer = buf;
      if (this.loopEnabled && this.loopEnd > this.loopStart) {
        src.loop = true;
        src.loopStart = this.loopStart;
        src.loopEnd = Math.min(buf.duration, this.loopEnd);
      }
      src.connect(gainNode);
      return src;
    };

    this.sourceA = makeSource(this.bufferA, this.gainA);
    this.sourceB = this.bufferB ? makeSource(this.bufferB, this.gainB) : null;

    const now = ctx.currentTime + 0.01;
    this.startCtxTime = now;
    this.startOffset = startAt;
    this.isPlaying = true;

    this.sourceA.onended = () => {
      if (this.isPlaying && !this.loopEnabled) {
        this.isPlaying = false;
        this.startOffset = 0;
        this._stopSources();
        this._emitTime(0);
        this._emitState();
      }
    };

    this.sourceA.start(now, startAt);
    if (this.sourceB) {
      this.sourceB.start(now, Math.min(startAt, Math.max(0, this.bufferB.duration - 0.01)));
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
    this._stopSources();
    if (this.ctx) {
      this.ctx.close().catch(() => {});
      this.ctx = null;
    }
  }
}
