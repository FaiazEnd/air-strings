import type { Point } from '../engine/geometry';
import { midpoint } from '../engine/geometry';
import type {
  ActiveEndpointGrab,
  EngineSnapshot,
  HoveredEndpoint,
  PinchDebugState,
  PreviewString,
  SparkParticle,
  TrackedHand,
  VirtualString,
} from '../engine/gestureEngine';
import type { CoverRect } from '../vision/tracker';
import { drawLiveTrackingHud, TelemetryStats } from './hud';

/** Standard MediaPipe 21-landmark hand skeleton connections. */
const HAND_CONNECTIONS: ReadonlyArray<readonly [number, number]> = [
  [0, 1],
  [1, 2],
  [2, 3],
  [3, 4],
  [0, 5],
  [5, 6],
  [6, 7],
  [7, 8],
  [5, 9],
  [9, 10],
  [10, 11],
  [11, 12],
  [9, 13],
  [13, 14],
  [14, 15],
  [15, 16],
  [13, 17],
  [17, 18],
  [18, 19],
  [19, 20],
  [0, 17],
];

export interface RenderParams {
  ctx: CanvasRenderingContext2D;
  width: number;
  height: number;
  video: HTMLVideoElement | null;
  coverRect: CoverRect;
  hands: TrackedHand[];
  facePoints: Point[];
  snapshot: EngineSnapshot;
  stats: TelemetryStats;
  showHud: boolean;
  demoPointer: Point | null;
}

export function renderFrame(params: RenderParams): void {
  const {
    ctx,
    width,
    height,
    video,
    coverRect,
    hands,
    facePoints,
    snapshot,
    stats,
    showHud,
    demoPointer,
  } = params;

  ctx.clearRect(0, 0, width, height);

  // 1. Background: mirrored webcam feed or studio grid in demo mode
  if (video && video.readyState >= 2 && stats.mode === 'camera') {
    ctx.save();
    ctx.translate(width, 0);
    ctx.scale(-1, 1);
    const mirroredX = width - (coverRect.x + coverRect.width);
    ctx.drawImage(video, mirroredX, coverRect.y, coverRect.width, coverRect.height);
    ctx.restore();
  } else {
    drawDemoBackdrop(ctx, width, height);
  }

  // 2. Optional subtle white face landmark dots
  if (facePoints.length > 0) {
    drawFaceDots(ctx, facePoints);
  }

  // 3. Anchored virtual strings (vibrating glow + active resize highlight)
  const grabbedStringIds = new Set(snapshot.activeGrabs.map((g) => g.stringId));
  for (const s of snapshot.strings) {
    drawAnchoredString(ctx, s, grabbedStringIds.has(s.id));
  }

  // 3b. Magnetic endpoint hover & active grab rings (for shortening / resizing a side)
  drawEndpointIndicators(ctx, snapshot.hoveredEndpoints, snapshot.activeGrabs);

  // 4. Live preview string while pinching / dragging
  if (snapshot.previewString) {
    drawPreviewString(ctx, snapshot.previewString);
  }

  // 5. Pluck sparks
  drawSparks(ctx, snapshot.sparks);

  // 6. MediaPipe hand skeletons (red bones + lime/yellow joints, matching the reel)
  if (hands.length > 0) {
    drawHands(ctx, hands, snapshot.pinchStates);
  }

  // 7. Subtle cursor reticle in Demo mode
  if (stats.mode === 'demo' && demoPointer) {
    drawDemoCursor(ctx, demoPointer);
  }

  // 8. Live tracking telemetry HUD
  if (showHud) {
    drawLiveTrackingHud(ctx, width, height, snapshot, stats);
  }
}

function drawDemoBackdrop(
  ctx: CanvasRenderingContext2D,
  width: number,
  height: number,
): void {
  const grad = ctx.createRadialGradient(
    width * 0.5,
    height * 0.42,
    40,
    width * 0.5,
    height * 0.5,
    Math.max(width, height) * 0.75,
  );
  grad.addColorStop(0, '#121928');
  grad.addColorStop(1, '#07090e');
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, width, height);

  ctx.save();
  ctx.strokeStyle = 'rgba(144, 224, 239, 0.05)';
  ctx.lineWidth = 1;
  const grid = 48;
  ctx.beginPath();
  for (let x = grid; x < width; x += grid) {
    ctx.moveTo(x, 0);
    ctx.lineTo(x, height);
  }
  for (let y = grid; y < height; y += grid) {
    ctx.moveTo(0, y);
    ctx.lineTo(width, y);
  }
  ctx.stroke();
  ctx.restore();
}

function drawFaceDots(ctx: CanvasRenderingContext2D, points: Point[]): void {
  ctx.save();
  ctx.fillStyle = 'rgba(255, 255, 255, 0.72)';
  for (const p of points) {
    ctx.beginPath();
    ctx.arc(p.x, p.y, 1.8, 0, Math.PI * 2);
    ctx.fill();
  }
  ctx.restore();
}

function drawHands(
  ctx: CanvasRenderingContext2D,
  hands: TrackedHand[],
  pinchStates: readonly PinchDebugState[],
): void {
  const pinchMap = new Map(pinchStates.map((p) => [p.handId, p]));

  ctx.save();
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';

  for (const hand of hands) {
    const lm = hand.landmarks;
    if (lm.length < 21) continue;

    // Red skeleton lines matching the reel
    ctx.strokeStyle = 'rgba(255, 59, 48, 0.92)';
    ctx.lineWidth = 2.4;
    ctx.beginPath();
    for (const [a, b] of HAND_CONNECTIONS) {
      ctx.moveTo(lm[a].x, lm[a].y);
      ctx.lineTo(lm[b].x, lm[b].y);
    }
    ctx.stroke();

    // Bright green/yellow landmark dots
    for (let i = 0; i < lm.length; i++) {
      const isTip = i === 4 || i === 8 || i === 12 || i === 16 || i === 20;
      ctx.fillStyle = isTip ? '#ffe66d' : '#a8ff3e';
      ctx.beginPath();
      ctx.arc(lm[i].x, lm[i].y, isTip ? 4.4 : 3.2, 0, Math.PI * 2);
      ctx.fill();
    }

    // Pinch readiness meter + glowing pinch halo
    const pState = pinchMap.get(hand.id);
    if (pState) {
      if (pState.pinching) {
        const ringColor = pState.grabbingEndpoint ? '#ffd166' : '#90e0ef';
        const glowColor = pState.grabbingEndpoint ? '#f59e0b' : '#4cc9f0';
        ctx.strokeStyle = ringColor;
        ctx.lineWidth = 2.6;
        ctx.shadowColor = glowColor;
        ctx.shadowBlur = 16;
        ctx.beginPath();
        ctx.arc(pState.pinchPoint.x, pState.pinchPoint.y, 13, 0, Math.PI * 2);
        ctx.stroke();
        ctx.shadowBlur = 0;
      } else if (pState.pinchStrength > 0.25) {
        // Converging visual guide between thumb tip (4) and index tip (8) as you close to pinch
        const alpha = (pState.pinchStrength - 0.25) * 0.9;
        ctx.strokeStyle = `rgba(144, 224, 239, ${alpha.toFixed(2)})`;
        ctx.lineWidth = 1.6;
        ctx.beginPath();
        ctx.moveTo(lm[4].x, lm[4].y);
        ctx.lineTo(lm[8].x, lm[8].y);
        ctx.stroke();

        const radius = 20 - pState.pinchStrength * 7;
        ctx.beginPath();
        ctx.arc(pState.pinchPoint.x, pState.pinchPoint.y, radius, 0, Math.PI * 2);
        ctx.stroke();
      }
    }
  }

  ctx.restore();
}

function drawPreviewString(
  ctx: CanvasRenderingContext2D,
  preview: PreviewString,
): void {
  const { p1, p2, lengthPx, note, ready, confirmProgress } = preview;

  ctx.save();
  if (ready) {
    // Solid bright cyan glow signals releasing now will cleanly anchor the string
    ctx.strokeStyle = 'rgba(76, 201, 240, 0.55)';
    ctx.lineWidth = 7;
    ctx.shadowColor = '#4cc9f0';
    ctx.shadowBlur = 16;
    ctx.beginPath();
    ctx.moveTo(p1.x, p1.y);
    ctx.lineTo(p2.x, p2.y);
    ctx.stroke();

    ctx.strokeStyle = '#e0f7ff';
    ctx.lineWidth = 2.2;
    ctx.shadowBlur = 0;
    ctx.beginPath();
    ctx.moveTo(p1.x, p1.y);
    ctx.lineTo(p2.x, p2.y);
    ctx.stroke();
  } else {
    ctx.setLineDash([7, 6]);
    ctx.strokeStyle = `rgba(144, 224, 239, ${(0.35 + confirmProgress * 0.45).toFixed(2)})`;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(p1.x, p1.y);
    ctx.lineTo(p2.x, p2.y);
    ctx.stroke();
    ctx.setLineDash([]);
  }

  drawPinCap(ctx, p1, ready ? 6 : 4);
  drawPinCap(ctx, p2, ready ? 6 : 4);

  const mid = midpoint(p1, p2);
  if (ready) {
    drawNoteLabel(ctx, mid.x, mid.y - 16, `${note.name} · ${Math.round(lengthPx)}px`, 0.95);
  } else if (lengthPx >= 24) {
    drawNoteLabel(ctx, mid.x, mid.y - 16, 'pull apart...', 0.65);
  }
  ctx.restore();
}

function drawEndpointIndicators(
  ctx: CanvasRenderingContext2D,
  hovered: readonly HoveredEndpoint[],
  activeGrabs: readonly ActiveEndpointGrab[],
): void {
  ctx.save();

  for (const h of hovered) {
    ctx.strokeStyle = 'rgba(255, 209, 102, 0.72)';
    ctx.lineWidth = 2;
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    ctx.arc(h.point.x, h.point.y, 16, 0, Math.PI * 2);
    ctx.stroke();
    ctx.setLineDash([]);
  }

  for (const g of activeGrabs) {
    ctx.strokeStyle = '#ffd166';
    ctx.lineWidth = 2.8;
    ctx.shadowColor = '#f59e0b';
    ctx.shadowBlur = 14;
    ctx.beginPath();
    ctx.arc(g.point.x, g.point.y, 15, 0, Math.PI * 2);
    ctx.stroke();
    ctx.shadowBlur = 0;

    ctx.fillStyle = '#ffd166';
    ctx.beginPath();
    ctx.arc(g.point.x, g.point.y, 5.5, 0, Math.PI * 2);
    ctx.fill();
  }

  ctx.restore();
}

function drawAnchoredString(
  ctx: CanvasRenderingContext2D,
  s: VirtualString,
  beingResized: boolean,
): void {
  const { p1, p2, amplitude, phase, pluckT, direction, glow, note } = s;
  const dx = p2.x - p1.x;
  const dy = p2.y - p1.y;
  const len = Math.hypot(dx, dy) || 1;
  // Unit normal perpendicular to the string
  const nx = -dy / len;
  const ny = dx / len;

  const segments = 32;
  const buildWavePath = () => {
    ctx.beginPath();
    for (let i = 0; i <= segments; i++) {
      const t = i / segments;
      // Standing wave envelope biased toward the pluck point for realistic pluck shape
      const env = Math.sin(Math.PI * t);
      const localBias = 1 + 0.35 * Math.exp(-Math.pow((t - pluckT) / 0.28, 2));
      const disp =
        amplitude *
        direction *
        env *
        localBias *
        Math.sin(phase) *
        (1 + 0.15 * Math.sin(2 * Math.PI * t));
      const x = p1.x + dx * t + nx * disp;
      const y = p1.y + dy * t + ny * disp;
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
  };

  ctx.save();
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';

  // Outer cyan/blue electric glow pass
  buildWavePath();
  ctx.strokeStyle = `rgba(76, 201, 240, ${0.28 + glow * 0.55})`;
  ctx.lineWidth = 7 + glow * 8;
  ctx.shadowColor = '#4cc9f0';
  ctx.shadowBlur = 16 + glow * 18;
  ctx.stroke();

  // Mid soft white-blue halo
  buildWavePath();
  ctx.strokeStyle = `rgba(186, 242, 255, ${0.55 + glow * 0.4})`;
  ctx.lineWidth = 3.5 + glow * 2.5;
  ctx.shadowBlur = 8;
  ctx.stroke();

  // Crisp incandescent white core
  buildWavePath();
  ctx.strokeStyle = '#ffffff';
  ctx.lineWidth = 1.9 + glow * 0.8;
  ctx.shadowBlur = 0;
  ctx.stroke();

  // Bright end pins
  drawPinCap(ctx, p1, 4.8 + glow * 1.6);
  drawPinCap(ctx, p2, 4.8 + glow * 1.6);

  // Floating note label above midpoint (includes live pixel length while resizing a side)
  const mid = midpoint(p1, p2);
  const label = beingResized
    ? `${note.name} · ${Math.round(s.lengthPx)}px`
    : note.name;
  drawNoteLabel(ctx, mid.x, mid.y - 14, label, beingResized ? 0.98 : 0.72 + glow * 0.28);

  ctx.restore();
}

function drawPinCap(
  ctx: CanvasRenderingContext2D,
  p: Point,
  radius: number,
): void {
  ctx.fillStyle = '#ffffff';
  ctx.shadowColor = '#4cc9f0';
  ctx.shadowBlur = 10;
  ctx.beginPath();
  ctx.arc(p.x, p.y, radius, 0, Math.PI * 2);
  ctx.fill();
  ctx.shadowBlur = 0;
}

function drawNoteLabel(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  text: string,
  alpha: number,
): void {
  ctx.save();
  ctx.font = '700 13px ui-monospace, SFMono-Regular, Menlo, Consolas, monospace';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  const metrics = ctx.measureText(text);
  const padX = 6;
  const boxW = metrics.width + padX * 2;
  const boxH = 20;

  ctx.fillStyle = `rgba(6, 10, 18, ${0.65 * alpha})`;
  ctx.beginPath();
  ctx.roundRect(x - boxW * 0.5, y - boxH * 0.5, boxW, boxH, 5);
  ctx.fill();

  ctx.fillStyle = `rgba(240, 248, 255, ${alpha})`;
  ctx.fillText(text, x, y + 0.5);
  ctx.restore();
}

function drawSparks(
  ctx: CanvasRenderingContext2D,
  sparks: readonly SparkParticle[],
): void {
  if (sparks.length === 0) return;
  ctx.save();
  for (const sp of sparks) {
    const a = Math.max(0, sp.life / sp.maxLife);
    ctx.fillStyle = `rgba(180, 244, 255, ${a})`;
    ctx.beginPath();
    ctx.arc(sp.x, sp.y, 1.5 + a * 2.2, 0, Math.PI * 2);
    ctx.fill();
  }
  ctx.restore();
}

function drawDemoCursor(ctx: CanvasRenderingContext2D, p: Point): void {
  ctx.save();
  ctx.strokeStyle = 'rgba(144, 224, 239, 0.75)';
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  ctx.arc(p.x, p.y, 8, 0, Math.PI * 2);
  ctx.stroke();
  ctx.restore();
}
