import { StringSynth } from './audio/stringSynth';
import { GestureEngine, PluckEvent } from './engine/gestureEngine';
import type { Point } from './engine/geometry';
import type { ScaleMode } from './engine/music';
import { renderFrame } from './render/canvasRenderer';
import { computeCoverRect, VisionTracker } from './vision/tracker';

const video = document.getElementById('webcam') as HTMLVideoElement;
const canvas = document.getElementById('stage') as HTMLCanvasElement;
const ctx = canvas.getContext('2d')!;

const startOverlay = document.getElementById('start-overlay') as HTMLDivElement;
const toolbar = document.getElementById('toolbar') as HTMLElement;
const startStatus = document.getElementById('start-status') as HTMLParagraphElement;
const btnStartCamera = document.getElementById('btn-start-camera') as HTMLButtonElement;
const btnStartDemo = document.getElementById('btn-start-demo') as HTMLButtonElement;
const modeBadge = document.getElementById('mode-badge') as HTMLSpanElement;
const btnFace = document.getElementById('btn-face') as HTMLButtonElement;
const btnHud = document.getElementById('btn-hud') as HTMLButtonElement;
const btnMute = document.getElementById('btn-mute') as HTMLButtonElement;
const btnUndo = document.getElementById('btn-undo') as HTMLButtonElement;
const btnClear = document.getElementById('btn-clear') as HTMLButtonElement;
const btnDemoToggle = document.getElementById('btn-demo-toggle') as HTMLButtonElement;
const hintToast = document.getElementById('hint-toast') as HTMLDivElement;
const scaleButtons = Array.from(
  document.querySelectorAll<HTMLButtonElement>('[data-scale]'),
);

const tracker = new VisionTracker();
const engine = new GestureEngine();
const synth = new StringSynth();

let mode: 'camera' | 'demo' = 'camera';
let running = false;
let showHud = true;
let mediaStream: MediaStream | null = null;
let viewportWidth = window.innerWidth;
let viewportHeight = window.innerHeight;
let fps = 60;
let lastFrameTime = performance.now();
let lastInferenceMs = 0;

// Mouse / touch demo tracking
let demoPointer: Point | null = null;
let lastPointerTime = 0;
let isDraggingString = false;

function resizeCanvas(): void {
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  viewportWidth = window.innerWidth;
  viewportHeight = window.innerHeight;
  canvas.width = Math.round(viewportWidth * dpr);
  canvas.height = Math.round(viewportHeight * dpr);
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
}

window.addEventListener('resize', resizeCanvas);
resizeCanvas();

let toastTimer: number | null = null;
function showHint(message: string, durationMs = 3400): void {
  hintToast.textContent = message;
  hintToast.classList.remove('hidden');
  if (toastTimer !== null) window.clearTimeout(toastTimer);
  toastTimer = window.setTimeout(() => {
    hintToast.classList.add('hidden');
  }, durationMs);
}

function setScale(scale: ScaleMode): void {
  engine.setScale(scale);
  for (const btn of scaleButtons) {
    btn.classList.toggle('active', btn.dataset.scale === scale);
  }
  showHint(`Scale: ${scale.toUpperCase()}`);
}

function triggerPlucks(plucks: PluckEvent[]): void {
  for (const p of plucks) {
    synth.pluck(p.note.frequency, p.velocityNorm, p.pluckT, p.pan);
  }
}

function seedDemoStrings(): void {
  if (engine.getSnapshot().strings.length > 0) return;
  const cx = viewportWidth * 0.5;
  const cy = viewportHeight * 0.52;
  const layouts: Array<[number, number, number]> = [
    [500, -75, -18],
    [400, -20, -10],
    [320, 35, 8],
    [250, 90, 22],
  ];
  const now = performance.now();
  for (const [len, yOff, tilt] of layouts) {
    const half = len * 0.5;
    engine.startPointerPull({ x: cx - half, y: cy + yOff - tilt }, now - 500);
    engine.updatePointerPull({ x: cx + half, y: cy + yOff + tilt }, viewportWidth);
    engine.endPointerPull(now - 500);
  }
}

async function startCameraMode(): Promise<void> {
  btnStartCamera.disabled = true;
  startStatus.classList.remove('error');

  try {
    await synth.ensureUnlocked();
    startStatus.textContent = 'Requesting webcam access...';

    if (!navigator.mediaDevices?.getUserMedia) {
      throw new Error('Webcam API unavailable in this browser context.');
    }

    mediaStream = await navigator.mediaDevices.getUserMedia({
      video: {
        width: { ideal: 1280 },
        height: { ideal: 720 },
        facingMode: 'user',
      },
      audio: false,
    });

    video.srcObject = mediaStream;
    await video.play();

    await tracker.init((msg) => {
      startStatus.textContent = msg;
    });

    mode = 'camera';
    updateModeUI();
    enterStage();
    showHint('Pinch BOTH hands to pull a string · Pinch either side pin to shorten/tune · Flick to play', 5500);
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    startStatus.textContent = `Camera error: ${message} — You can still use Mouse Demo mode.`;
    startStatus.classList.add('error');
    btnStartCamera.disabled = false;
  }
}

async function startDemoMode(): Promise<void> {
  await synth.ensureUnlocked();
  stopCameraStream();
  mode = 'demo';
  updateModeUI();
  enterStage();
  seedDemoStrings();
  showHint('Demo mode: Drag empty space for a new string · Drag any end pin to shorten/tune · Swipe to strum', 5500);
}

function stopCameraStream(): void {
  if (mediaStream) {
    for (const track of mediaStream.getTracks()) track.stop();
    mediaStream = null;
  }
  video.srcObject = null;
}

function updateModeUI(): void {
  modeBadge.textContent = mode === 'camera' ? 'CAMERA' : 'MOUSE DEMO';
  btnDemoToggle.textContent = mode === 'camera' ? 'Demo Mode' : 'Use Camera';
  btnFace.classList.toggle('hidden', mode !== 'camera');
}

function enterStage(): void {
  startOverlay.classList.add('hidden');
  toolbar.classList.remove('hidden');
  if (!running) {
    running = true;
    lastFrameTime = performance.now();
    requestAnimationFrame(loop);
  }
}

function loop(now: number): void {
  if (!running) return;

  const dtMs = Math.max(1, now - lastFrameTime);
  lastFrameTime = now;
  const instantFps = 1000 / dtMs;
  fps = fps * 0.88 + instantFps * 0.12;

  const coverRect = computeCoverRect(
    video.videoWidth || viewportWidth,
    video.videoHeight || viewportHeight,
    viewportWidth,
    viewportHeight,
  );

  let hands: ReturnType<VisionTracker['detect']>['hands'] = [];
  let facePoints: Point[] = [];

  if (mode === 'camera') {
    const result = tracker.detect(video, now, coverRect);
    hands = result.hands;
    facePoints = result.facePoints;
    lastInferenceMs = lastInferenceMs * 0.75 + result.inferenceMs * 0.25;

    const plucks = engine.update({
      timestampMs: now,
      viewportWidth,
      viewportHeight,
      hands,
      faceCount: result.faceCount,
    });
    triggerPlucks(plucks);
  } else {
    lastInferenceMs = 0.5;
    engine.stepPhysics(Math.min(dtMs, 50) / 1000);
  }

  renderFrame({
    ctx,
    width: viewportWidth,
    height: viewportHeight,
    video: mode === 'camera' ? video : null,
    coverRect,
    hands,
    facePoints,
    snapshot: engine.getSnapshot(),
    stats: {
      fps,
      inferenceMs: lastInferenceMs,
      mode,
    },
    showHud,
    demoPointer,
  });

  requestAnimationFrame(loop);
}

// --- UI Event Listeners ---

btnStartCamera.addEventListener('click', () => void startCameraMode());
btnStartDemo.addEventListener('click', () => void startDemoMode());

for (const btn of scaleButtons) {
  btn.addEventListener('click', () => {
    const scale = btn.dataset.scale as ScaleMode | undefined;
    if (scale) setScale(scale);
  });
}

btnFace.addEventListener('click', async () => {
  const next = !tracker.isFaceEnabled();
  btnFace.textContent = next ? 'Face: Loading...' : 'Face: Off';
  const active = await tracker.setFaceEnabled(next);
  btnFace.textContent = active ? 'Face: On' : 'Face: Off';
  btnFace.classList.toggle('active', active);
});

btnHud.addEventListener('click', () => {
  showHud = !showHud;
  btnHud.textContent = showHud ? 'HUD: On' : 'HUD: Off';
  btnHud.classList.toggle('active', showHud);
});

btnMute.addEventListener('click', () => {
  const muted = !synth.isMuted();
  synth.setMuted(muted);
  btnMute.textContent = muted ? 'Audio: Muted' : 'Audio: On';
  btnMute.classList.toggle('active', muted);
});

btnUndo.addEventListener('click', () => engine.undoString());
btnClear.addEventListener('click', () => engine.clearStrings());

btnDemoToggle.addEventListener('click', () => {
  if (mode === 'camera') {
    void startDemoMode();
  } else {
    startOverlay.classList.remove('hidden');
    void startCameraMode();
  }
});

// Keyboard shortcuts
window.addEventListener('keydown', (e) => {
  if (!running) return;
  const key = e.key.toLowerCase();
  if (key === '1') setScale('pentatonic');
  else if (key === '2') setScale('major');
  else if (key === '3') setScale('chromatic');
  else if (key === 'c') engine.clearStrings();
  else if (key === 'z') engine.undoString();
  else if (key === 'h') btnHud.click();
  else if (key === 'm') btnMute.click();
  else if (key === 'f' && mode === 'camera') btnFace.click();
});

// Mouse / Touch interaction (works in Demo mode, and also lets you pluck/pull with pointer anytime)
function getCanvasPoint(e: PointerEvent): Point {
  const rect = canvas.getBoundingClientRect();
  return {
    x: e.clientX - rect.left,
    y: e.clientY - rect.top,
  };
}

canvas.addEventListener('pointerdown', (e) => {
  if (!running) return;
  void synth.ensureUnlocked();
  const pt = getCanvasPoint(e);
  demoPointer = pt;
  lastPointerTime = performance.now();
  isDraggingString = true;
  canvas.setPointerCapture(e.pointerId);
  engine.startPointerPull(pt, lastPointerTime);
});

canvas.addEventListener('pointermove', (e) => {
  if (!running) return;
  const pt = getCanvasPoint(e);
  const now = performance.now();

  if (isDraggingString) {
    engine.updatePointerPull(pt, viewportWidth, now);
  } else {
    engine.hoverPointer(pt);
    if (demoPointer && lastPointerTime > 0) {
      const dtMs = now - lastPointerTime;
      const plucks = engine.swipePointer(demoPointer, pt, dtMs, now, viewportWidth);
      triggerPlucks(plucks);
    }
  }

  demoPointer = pt;
  lastPointerTime = now;
});

function finishPointerDrag(e: PointerEvent): void {
  if (!isDraggingString) return;
  isDraggingString = false;
  if (canvas.hasPointerCapture(e.pointerId)) {
    canvas.releasePointerCapture(e.pointerId);
  }
  engine.endPointerPull(performance.now());
}

canvas.addEventListener('pointerup', finishPointerDrag);
canvas.addEventListener('pointercancel', finishPointerDrag);
canvas.addEventListener('pointerleave', () => {
  if (!isDraggingString) {
    demoPointer = null;
    engine.hoverPointer(null);
  }
});
