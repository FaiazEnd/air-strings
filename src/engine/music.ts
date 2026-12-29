import { clamp } from './geometry';

export type ScaleMode = 'pentatonic' | 'major' | 'chromatic';

export interface NoteInfo {
  name: string;
  midi: number;
  frequency: number;
}

const NOTE_NAMES_FLAT = [
  'C',
  'D♭',
  'D',
  'E♭',
  'E',
  'F',
  'G♭',
  'G',
  'A♭',
  'A',
  'B♭',
  'B',
] as const;

/** MIDI notes for each scale (low to high). */
export const SCALES: Record<ScaleMode, readonly number[]> = {
  // C Major Pentatonic from C3 (48) to C5 (72): harmonious chords on any strum
  pentatonic: [48, 50, 52, 55, 57, 60, 62, 64, 67, 69, 72],
  // C Major diatonic from C3 (48) to C5 (72)
  major: [48, 50, 52, 53, 55, 57, 59, 60, 62, 64, 65, 67, 69, 71, 72],
  // Chromatic from F3 (53) to C5 (72) — includes A♭3, C4, G4, A♭4 like the reel
  chromatic: [
    53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71,
    72,
  ],
};

export function midiToFrequency(midi: number): number {
  return 440 * Math.pow(2, (midi - 69) / 12);
}

export function midiToNoteName(midi: number): string {
  const octave = Math.floor(midi / 12) - 1;
  const pitchClass = ((midi % 12) + 12) % 12;
  return `${NOTE_NAMES_FLAT[pitchClass]}${octave}`;
}

export function midiToNoteInfo(midi: number): NoteInfo {
  return {
    midi,
    name: midiToNoteName(midi),
    frequency: midiToFrequency(midi),
  };
}

/**
 * Maps a virtual string's pixel length inversely to a musical note:
 * longer strings -> lower pitch; shorter strings -> higher pitch.
 */
export function lengthToNote(
  lengthPx: number,
  viewportWidth: number,
  scale: ScaleMode,
): NoteInfo {
  const notes = SCALES[scale];
  const minLen = Math.max(90, viewportWidth * 0.11);
  const maxLen = Math.max(420, viewportWidth * 0.56);

  const normalizedLength = clamp((lengthPx - minLen) / (maxLen - minLen), 0, 1);
  const pitchPosition = 1 - normalizedLength;
  const index = Math.round(pitchPosition * (notes.length - 1));
  return midiToNoteInfo(notes[clamp(index, 0, notes.length - 1)]);
}
