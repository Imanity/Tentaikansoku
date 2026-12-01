// 笔刷（蒙版修正、梯度排除区域）的纯函数：坐标换算、笔迹采样、在画布上绘制。
// 坐标约定见后端 core.segment.Stroke：x 除以宽度、y 除以高度（原点为图像左上角），半径为宽度的比例。
export type Point = [number, number];

/** 一笔：蒙版笔刷（sky / ground / erase）与梯度排除区域（exclude / erase）共用。 */
export interface BrushStroke<L extends string = string> {
  label: L;
  radius: number;
  points: Point[];
}

export const MIN_RADIUS = 0.002;
export const MAX_RADIUS = 0.05;
export const DEFAULT_RADIUS = 0.01;
/** 相邻笔迹点的最小间距（相对半径）：足够平滑，又不让点数膨胀。 */
const STEP_RATIO = 0.3;
/** 与后端坐标校验一致：允许略超出画面，便于涂到边缘。 */
const COORD_MARGIN = 0.25;

/** 显示颜色，与后端预览一致（蓝 = 加天空，红 = 加地景，橙 = 梯度排除区域）。 */
export const STROKE_COLORS: Readonly<Record<string, string>> = {
  sky: 'rgb(60, 170, 255)',
  ground: 'rgb(230, 50, 50)',
  exclude: 'rgb(255, 170, 0)',
  erase: 'rgb(0, 0, 0)',
};

export interface ImageFrame {
  /** 图像左上角在元素中的位置（像素）。 */
  x: number;
  y: number;
  /** 图像像素 → 屏幕像素的缩放。 */
  scale: number;
  /** 图像尺寸（像素）。 */
  width: number;
  height: number;
}

/** 元素坐标 → 归一化图像坐标（保留 4 位小数，约为代理图的 0.2 像素）。 */
export function toNormalized(frame: ImageFrame, ex: number, ey: number): Point {
  const nx = (ex - frame.x) / frame.scale / frame.width;
  const ny = (ey - frame.y) / frame.scale / frame.height;
  return [clampCoord(nx), clampCoord(ny)];
}

function clampCoord(v: number): number {
  const clamped = Math.min(1 + COORD_MARGIN, Math.max(-COORD_MARGIN, v));
  return Math.round(clamped * 10_000) / 10_000;
}

/** 新点离上一点足够远（以图像宽度为单位）时才记录。 */
export function shouldAppend(last: Point, next: Point, radius: number, aspect: number): boolean {
  const dx = next[0] - last[0];
  const dy = (next[1] - last[1]) / aspect; // aspect = 宽 / 高：y 换算到宽度单位
  return Math.hypot(dx, dy) >= radius * STEP_RATIO;
}

export function clampRadius(radius: number): number {
  return Math.min(MAX_RADIUS, Math.max(MIN_RADIUS, Math.round(radius * 10_000) / 10_000));
}

/** 在 ``width × height`` 的画布上按顺序绘制笔刷：橡皮擦掉此前画过的部分。 */
export function drawStrokes(
  ctx: CanvasRenderingContext2D,
  strokes: readonly BrushStroke[],
  width: number,
  height: number,
): void {
  ctx.clearRect(0, 0, width, height);
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';
  for (const stroke of strokes) {
    const first = stroke.points[0];
    if (!first) continue;
    ctx.globalCompositeOperation = stroke.label === 'erase' ? 'destination-out' : 'source-over';
    ctx.strokeStyle = ctx.fillStyle = STROKE_COLORS[stroke.label] ?? 'rgb(255, 255, 255)';
    const r = stroke.radius * width;
    ctx.beginPath();
    ctx.arc(first[0] * width, first[1] * height, r, 0, Math.PI * 2);
    ctx.fill();
    if (stroke.points.length > 1) {
      ctx.lineWidth = 2 * r;
      ctx.beginPath();
      ctx.moveTo(first[0] * width, first[1] * height);
      for (const [x, y] of stroke.points.slice(1)) ctx.lineTo(x * width, y * height);
      ctx.stroke();
    }
  }
  ctx.globalCompositeOperation = 'source-over';
}
