import { describe, expect, it } from 'vitest';
import {
  lengthToNote,
  midiToFrequency,
  midiToNoteName,
  ScaleMode,
} from '../src/engine/music';

describe('music mapping', () => {
  it('converts MIDI numbers to exact concert pitch frequencies and flat note names', () => {
    expect(midiToFrequency(69)).toBeCloseTo(440, 6);
    expect(midiToFrequency(60)).toBeCloseTo(261.6256, 3);
    expect(midiToNoteName(60)).toBe('C4');
    expect(midiToNoteName(68)).toBe('A♭4');
    expect(midiToNoteName(56)).toBe('A♭3');
    expect(midiToNoteName(67)).toBe('G4');
  });

  it('maps longer strings to lower notes and shorter strings to higher notes across all scales', () => {
    const scales: ScaleMode[] = ['pentatonic', 'major', 'chromatic'];
    for (const scale of scales) {
      const shortNote = lengthToNote(120, 1280, scale);
      const midNote = lengthToNote(380, 1280, scale);
      const longNote = lengthToNote(700, 1280, scale);

      expect(shortNote.midi).toBeGreaterThan(midNote.midi);
      expect(midNote.midi).toBeGreaterThan(longNote.midi);
      expect(shortNote.frequency).toBeGreaterThan(longNote.frequency);
    }
  });

  it('clamps extreme string lengths without throwing', () => {
    const tiny = lengthToNote(0, 1280, 'pentatonic');
    const huge = lengthToNote(5000, 1280, 'pentatonic');
    expect(tiny.name).toBe('C5');
    expect(huge.name).toBe('C3');
  });
});
