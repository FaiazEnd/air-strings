import { clamp } from '../engine/geometry';

/**
 * Polyphonic acoustic plucked-string synthesizer using Karplus-Strong synthesis.
 * Generates short fractional-delay AudioBuffers on-the-fly (~0.3 ms) with
 * velocity-mapped brightness, pluck-position comb filtering, and stereo panning.
 */
export class StringSynth {
  private ctx: AudioContext | null = null;
  private masterGain: GainNode | null = null;
  private muted = false;

  public async ensureUnlocked(): Promise<void> {
    if (!this.ctx) {
      const AudioCtx =
        window.AudioContext ||
        (window as unknown as { webkitAudioContext: typeof AudioContext })
          .webkitAudioContext;
      this.ctx = new AudioCtx();

      const bodyFilter = this.ctx.createBiquadFilter();
      bodyFilter.type = 'peaking';
      bodyFilter.frequency.value = 220;
      bodyFilter.Q.value = 1.1;
      bodyFilter.gain.value = 3.5;

      const airFilter = this.ctx.createBiquadFilter();
      airFilter.type = 'lowpass';
      airFilter.frequency.value = 7200;

      const compressor = this.ctx.createDynamicsCompressor();
      compressor.threshold.value = -14;
      compressor.knee.value = 18;
      compressor.ratio.value = 4;
      compressor.attack.value = 0.003;
      compressor.release.value = 0.15;

      this.masterGain = this.ctx.createGain();
      this.masterGain.gain.value = this.muted ? 0 : 0.85;

      bodyFilter.connect(airFilter);
      airFilter.connect(compressor);
      compressor.connect(this.masterGain);
      this.masterGain.connect(this.ctx.destination);

      this.inputNode = bodyFilter;
    }

    if (this.ctx.state === 'suspended') {
      await this.ctx.resume();
    }
  }

  private inputNode: AudioNode | null = null;

  public setMuted(muted: boolean): void {
    this.muted = muted;
    if (this.masterGain && this.ctx) {
      this.masterGain.gain.setTargetAtTime(
        muted ? 0 : 0.85,
        this.ctx.currentTime,
        0.015,
      );
    }
  }

  public isMuted(): boolean {
    return this.muted;
  }

  public pluck(
    frequency: number,
    velocityNorm: number,
    pluckT = 0.5,
    pan = 0,
  ): void {
    if (!this.ctx || !this.inputNode || this.muted) return;
    if (this.ctx.state === 'suspended') {
      void this.ctx.resume();
    }

    const buffer = this.synthesizeKarplusStrong(
      this.ctx,
      frequency,
      clamp(velocityNorm, 0.2, 1),
      clamp(pluckT, 0.1, 0.9),
    );

    const source = this.ctx.createBufferSource();
    source.buffer = buffer;

    const voiceGain = this.ctx.createGain();
    voiceGain.gain.value = 0.35 + velocityNorm * 0.5;

    source.connect(voiceGain);

    if (typeof this.ctx.createStereoPanner === 'function') {
      const panner = this.ctx.createStereoPanner();
      panner.pan.value = clamp(pan, -0.85, 0.85);
      voiceGain.connect(panner);
      panner.connect(this.inputNode);
    } else {
      voiceGain.connect(this.inputNode);
    }

    source.start();
  }

  private synthesizeKarplusStrong(
    ctx: AudioContext,
    frequency: number,
    velocity: number,
    pluckT: number,
  ): AudioBuffer {
    const sampleRate = ctx.sampleRate;
    const durationSec = 2.4;
    const totalSamples = Math.floor(sampleRate * durationSec);
    const buffer = ctx.createBuffer(1, totalSamples, sampleRate);
    const out = buffer.getChannelData(0);

    // Exact fractional period for accurate pitch across high notes
    const periodFloat = Math.max(8, sampleRate / frequency);
    const delayLen = Math.floor(periodFloat);
    const frac = periodFloat - delayLen;

    // 1. Exciter burst: velocity-shaped low-pass filtered noise
    const exciter = new Float32Array(delayLen + 2);
    const brightness = 0.22 + velocity * 0.68;
    let lpState = 0;
    for (let i = 0; i < exciter.length; i++) {
      const white = Math.random() * 2 - 1;
      lpState = lpState + brightness * (white - lpState);
      exciter[i] = lpState;
    }

    // Remove DC offset from exciter
    let mean = 0;
    for (let i = 0; i < exciter.length; i++) mean += exciter[i];
    mean /= exciter.length;
    for (let i = 0; i < exciter.length; i++) exciter[i] -= mean;

    // 2. Pluck-position comb filter (bridge vs middle of string timbre)
    const pickOffset = Math.max(
      1,
      Math.min(delayLen - 1, Math.round(pluckT * delayLen * 0.5)),
    );
    const ring = new Float32Array(delayLen + 2);
    for (let i = 0; i < ring.length; i++) {
      const delayed = i >= pickOffset ? exciter[i - pickOffset] : 0;
      ring[i] = (exciter[i] - 0.65 * delayed) * 0.85;
    }

    // 3. Frequency-compensated feedback damping (natural sustain ~2.1s)
    const targetDecaySec = 1.85 + (1 - clamp((frequency - 130) / 450, 0, 1)) * 0.65;
    const feedback = Math.min(
      0.9985,
      Math.pow(0.002, periodFloat / (targetDecaySec * sampleRate)),
    );

    // 4. Karplus-Strong delay loop with fractional linear interpolation
    const ringSize = delayLen + 1;
    let idx = 0;
    let prevSample = ring[0];
    const attackSamples = Math.max(1, Math.floor(sampleRate * 0.0015));
    const releaseStart = Math.floor(totalSamples * 0.82);

    for (let n = 0; n < totalSamples; n++) {
      const nextIdx = (idx + 1) % ringSize;
      const next2Idx = (idx + 2) % ringSize;

      // Fractional delay read
      const sampleA = ring[idx] * (1 - frac) + ring[nextIdx] * frac;
      const sampleB = ring[nextIdx] * (1 - frac) + ring[next2Idx] * frac;

      // Lowpass averaging filter inside the string loop
      const filtered = 0.5 * (sampleA + sampleB) * feedback;
      // Blend slightly with previous sample for softer high-frequency rolloff
      const warm = 0.88 * filtered + 0.12 * prevSample * feedback;
      prevSample = warm;
      ring[idx] = warm;

      let env = 1;
      if (n < attackSamples) {
        env = n / attackSamples;
      } else if (n > releaseStart) {
        env = (totalSamples - n) / (totalSamples - releaseStart);
      }

      out[n] = sampleA * env;
      idx = nextIdx;
    }

    return buffer;
  }
}
