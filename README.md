# Air Strings

Play glowing virtual strings in mid-air with your webcam.

Pinch with both hands to pull and anchor a string anywhere on screen—its length sets its musical pitch—then flick or strum through your strings with your fingers to play polyphonic acoustic guitar/harp notes.

Built with **pre-trained MediaPipe Vision Tasks** (zero ML training required), **HTML5 Canvas**, and a custom **Karplus-Strong Web Audio synthesizer**.

## Features

- **Zero-Training Real-Time Hand & Face Tracking** — Powered by `@mediapipe/tasks-vision` (`HandLandmarker` + optional `FaceLandmarker`) running locally in your browser at ~30–60 FPS.
- **Scale-Invariant Pinch Hysteresis** — Normalized thumb–index distance relative to palm size prevents accidental triggers at any distance from the camera.
- **Length-to-Pitch Mapping** — Longer strings produce lower notes; shorter strings produce higher notes. Switch on the fly between **Pentatonic** (default), **Major**, and **Chromatic** scales.
- **Karplus-Strong Plucked String Audio** — Pure Web Audio API synthesis with pluck-velocity brightness, pluck-position comb filtering, stereo panning, and full chord polyphony.
- **Live Tracking Telemetry HUD** — Real-time FPS, inference latency (`ms`), hand/point/face/string counters, and scrolling event log (`pinch`, `pull a string`, `let go`, `flick`).
- **Mouse / Touch Demo Mode** — Drag to pull strings and swipe across them to strum, even without a webcam.

## Quick Start

```bash
npm install
npm run dev
```

Open `http://localhost:5173`, click **Start Camera & Audio**, and allow webcam access.

## Controls

| Action / Key | Behavior |
| :--- | :--- |
| **Both hands pinch & pull** | Stretch a live preview string between both hands; release once glowing solid to anchor |
| **Pinch either end pin** | Grab one side of an existing string to shorten, lengthen, or retune it live (even while plucking with your other hand) |
| **Flick fingertip across string** | Pluck / strum the string (velocity controls volume & tone) |
| **`1` / `2` / `3`** | Switch scale: `Pentatonic` / `Major` / `Chromatic` |
| **`Z`** | Undo (remove the most recently created string) |
| **`C`** | Clear all strings |
| **`F`** | Toggle face landmarks overlay |
| **`H`** | Toggle Live Tracking HUD |
| **`M`** | Mute / unmute audio |
| **Mouse Demo Mode** | Drag empty space to pull a new string · Drag either end pin of a string to shorten/retune it · Swipe swiftly across strings to strum |

## Architecture

```
src/
├── vision/tracker.ts        # MediaPipe HandLandmarker + optional FaceLandmarker
├── engine/geometry.ts       # 2D vector & exact segment-segment intersection math
├── engine/music.ts          # Scales (Pentatonic, Major, Chromatic) & length -> pitch
├── engine/gestureEngine.ts  # Pinch hysteresis, string anchoring, flick physics, HUD events
├── audio/stringSynth.ts     # Karplus-Strong polyphonic Web Audio synthesizer
├── render/canvasRenderer.ts # Glowing vibrating strings, hand skeleton, sparks, face dots
├── render/hud.ts            # Live tracking monospace telemetry overlay
└── main.ts                  # Webcam loop, UI controls, keyboard & mouse demo fallback
```

## Testing & Build

```bash
npm test        # Run Vitest unit tests (geometry, music, gesture state machine)
npm run build   # Type-check & build production bundle
```
