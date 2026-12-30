import type { EngineSnapshot, HudLogEntry } from '../engine/gestureEngine';

export interface TelemetryStats {
  fps: number;
  inferenceMs: number;
  mode: 'camera' | 'demo';
}

const LOG_COLORS: Record<HudLogEntry['kind'], { left: string; right: string }> = {
  info: { left: '#8e9bb0', right: '#9aa7bc' },
  pinch: { left: '#a5d8ff', right: '#ffffff' },
  create: { left: '#e5f4ff', right: '#90e0ef' },
  pluck: { left: '#ff9e9e', right: '#ffffff' },
};

/**
 * Renders the bottom-right dark monospace "live tracking" telemetry box
 * closely inspired by the reel's live tracking overlay.
 */
export function drawLiveTrackingHud(
  ctx: CanvasRenderingContext2D,
  width: number,
  height: number,
  snapshot: EngineSnapshot,
  stats: TelemetryStats,
): void {
  const boxW = Math.min(372, Math.max(290, width - 28));
  const rowH = 18;
  const maxRows = 10;
  const headerH = 28;
  const statsH = 24;
  const padX = 12;
  const padBottom = 10;
  const boxH = headerH + statsH + maxRows * rowH + padBottom;

  const x = width - boxW - 14;
  const y = height - boxH - 14;

  ctx.save();

  // Dark terminal backdrop
  ctx.fillStyle = 'rgba(6, 8, 12, 0.84)';
  ctx.strokeStyle = 'rgba(255, 255, 255, 0.24)';
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.roundRect(x, y, boxW, boxH, 4);
  ctx.fill();
  ctx.stroke();

  // Header divider
  ctx.strokeStyle = 'rgba(255, 255, 255, 0.16)';
  ctx.beginPath();
  ctx.moveTo(x, y + headerH);
  ctx.lineTo(x + boxW, y + headerH);
  ctx.stroke();

  // Header text
  ctx.font = '600 12px ui-monospace, SFMono-Regular, Menlo, Consolas, monospace';
  ctx.textBaseline = 'middle';
  ctx.textAlign = 'left';
  ctx.fillStyle = '#f1f5f9';
  ctx.fillText('live tracking', x + padX, y + headerH * 0.5);

  ctx.textAlign = 'right';
  ctx.fillStyle = '#b4f8c8';
  const fpsLabel = `${Math.round(stats.fps)} fps  ${Math.round(stats.inferenceMs)} ms`;
  ctx.fillText(fpsLabel, x + boxW - padX, y + headerH * 0.5);

  // Status bar (hands, points, face, strings)
  const statsY = y + headerH + statsH * 0.5;
  ctx.font = '500 11.5px ui-monospace, SFMono-Regular, Menlo, Consolas, monospace';
  ctx.textAlign = 'left';
  ctx.fillStyle = '#d4dce9';
  const faceStr = snapshot.faceCount > 0 ? String(snapshot.faceCount) : '-';
  const gapSummary =
    snapshot.pinchStates.length > 0
      ? snapshot.pinchStates
          .map((p) => `${p.gap.toFixed(2)}${p.pinching ? '*' : ''}`)
          .join(' ')
      : '-';
  const statsLine =
    stats.mode === 'demo'
      ? `mode demo   strings ${snapshot.strings.length}   scale ${snapshot.scale}`
      : `hands ${snapshot.handCount}  gap ${gapSummary}  face ${faceStr}  strings ${snapshot.strings.length}`;
  ctx.fillText(statsLine, x + padX, statsY, boxW - padX * 2);

  // Subtle divider under stats
  ctx.strokeStyle = 'rgba(255, 255, 255, 0.08)';
  ctx.beginPath();
  ctx.moveTo(x + padX, y + headerH + statsH);
  ctx.lineTo(x + boxW - padX, y + headerH + statsH);
  ctx.stroke();

  // Event log rows
  const logs = snapshot.logs.slice(-maxRows);
  const startY = y + headerH + statsH + 11;
  const rightColX = x + Math.round(boxW * 0.62);

  ctx.font = '400 11.5px ui-monospace, SFMono-Regular, Menlo, Consolas, monospace';
  for (let i = 0; i < logs.length; i++) {
    const entry = logs[i];
    const rowY = startY + i * rowH;
    const palette = LOG_COLORS[entry.kind];

    ctx.textAlign = 'left';
    ctx.fillStyle = palette.left;
    ctx.fillText(`> ${entry.left}`, x + padX, rowY, rightColX - x - padX - 8);

    ctx.fillStyle = palette.right;
    ctx.fillText(`-> ${entry.right}`, rightColX, rowY, x + boxW - rightColX - padX);
  }

  ctx.restore();
}
