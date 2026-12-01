import {
  type PointerEvent as ReactPointerEvent,
  useEffect,
  useEffectEvent,
  useRef,
  useState,
} from 'react';
import { useTranslation } from 'react-i18next';

import { type OverlayContext, useViewerOverlay } from '@/features/viewer/viewerOverlay';

import classes from './MaskStrokeLayer.module.css';
import {
  type BrushStroke,
  drawStrokes,
  type Point,
  shouldAppend,
  toNormalized,
} from './maskStrokes';

interface MaskStrokeLayerProps<L extends string> {
  strokes: readonly BrushStroke<L>[];
  tool: L;
  radius: number;
  onStroke: (stroke: BrushStroke<L>) => void;
}

const WHEEL_ZOOM = 1.2;

/** 滚轮缩放倍数：一格鼠标滚轮（约 100 像素）缩放 1.2 倍；触控板的细小滚动按比例缩放。 */
function wheelZoomFactor(e: WheelEvent): number {
  const pixels = e.deltaMode === WheelEvent.DOM_DELTA_LINE ? e.deltaY * 33 : e.deltaY;
  const ticks = Math.max(-3, Math.min(3, -pixels / 100));
  return WHEEL_ZOOM ** ticks;
}

function paint(
  canvas: HTMLCanvasElement | null,
  strokes: readonly BrushStroke[],
  current: BrushStroke | null,
  width: number,
  height: number,
): void {
  const ctx = canvas?.getContext('2d');
  if (!ctx) return;
  drawStrokes(ctx, current ? [...strokes, current] : strokes, width, height);
}

/** 笔刷编辑层（DeepZoomImage 的子组件）：随视口缩放平移的笔刷画布 + 指针接管。 */
export function MaskStrokeLayer<L extends string>(props: MaskStrokeLayerProps<L>) {
  const context = useViewerOverlay();
  return context ? <StrokeCanvas context={context} {...props} /> : null;
}

/** 左键涂抹、右键 / 中键拖动平移、滚轮缩放；笔刷画在代理图坐标的画布上。 */
function StrokeCanvas<L extends string>({
  context,
  strokes,
  tool,
  radius,
  onStroke,
}: MaskStrokeLayerProps<L> & { context: OverlayContext }) {
  const { t } = useTranslation();
  const { transform } = context;
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const surfaceRef = useRef<HTMLDivElement>(null);
  const currentRef = useRef<Point[] | null>(null);
  const panRef = useRef<{ x: number; y: number } | null>(null);
  const frameRef = useRef(0);
  const [cursor, setCursor] = useState<{ x: number; y: number } | null>(null);
  const width = Math.round(transform.width);
  const height = Math.round(transform.height);

  useEffect(() => {
    paint(canvasRef.current, strokes, null, width, height);
  }, [strokes, width, height]);

  useEffect(() => () => cancelAnimationFrame(frameRef.current), []);

  const onWheel = useEffectEvent((e: WheelEvent) => {
    e.preventDefault();
    const rect = (e.currentTarget as HTMLElement).getBoundingClientRect();
    context.zoomAt(wheelZoomFactor(e), e.clientX - rect.left, e.clientY - rect.top);
  });

  useEffect(() => {
    const surface = surfaceRef.current;
    if (!surface) return;
    // 需要 preventDefault 阻止页面滚动，React 的 onWheel 是被动监听，这里直接注册
    const handler = (e: WheelEvent) => onWheel(e);
    surface.addEventListener('wheel', handler, { passive: false });
    return () => surface.removeEventListener('wheel', handler);
  }, []);

  const local = (e: ReactPointerEvent<HTMLDivElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    return { x: e.clientX - rect.left, y: e.clientY - rect.top };
  };

  const repaintCurrent = () => {
    cancelAnimationFrame(frameRef.current);
    frameRef.current = requestAnimationFrame(() => {
      const points = currentRef.current;
      const current = points ? { label: tool, radius, points } : null;
      paint(canvasRef.current, strokes, current, width, height);
    });
  };

  const onPointerDown = (e: ReactPointerEvent<HTMLDivElement>) => {
    e.preventDefault();
    e.currentTarget.setPointerCapture(e.pointerId);
    if (e.button === 0) {
      const p = local(e);
      currentRef.current = [toNormalized(transform, p.x, p.y)];
      repaintCurrent();
    } else {
      panRef.current = { x: e.clientX, y: e.clientY };
    }
  };

  const onPointerMove = (e: ReactPointerEvent<HTMLDivElement>) => {
    const p = local(e);
    setCursor(p);
    const pan = panRef.current;
    if (pan) {
      context.panBy(e.clientX - pan.x, e.clientY - pan.y);
      panRef.current = { x: e.clientX, y: e.clientY };
      return;
    }
    const points = currentRef.current;
    const last = points?.at(-1);
    if (!points || !last) return;
    const next = toNormalized(transform, p.x, p.y);
    if (shouldAppend(last, next, radius, transform.width / transform.height)) {
      points.push(next);
      repaintCurrent();
    }
  };

  const finish = (commit: boolean) => {
    panRef.current = null;
    const points = currentRef.current;
    currentRef.current = null;
    if (!points) return;
    if (commit) onStroke({ label: tool, radius, points });
    else repaintCurrent();
  };

  const brush = 2 * radius * transform.width * transform.scale;
  return (
    <>
      <div className={classes.layer} aria-hidden>
        <canvas
          ref={canvasRef}
          width={width}
          height={height}
          className={classes.canvas}
          style={{
            width,
            height,
            transform: `translate(${transform.x}px, ${transform.y}px) scale(${transform.scale})`,
          }}
        />
      </div>
      <div
        ref={surfaceRef}
        className={classes.surface}
        data-tool={tool}
        role="application"
        aria-label={t('maskEdit.canvas')}
        onPointerDown={onPointerDown}
        onPointerMove={onPointerMove}
        onPointerUp={() => finish(true)}
        onPointerCancel={() => finish(false)}
        onPointerLeave={() => setCursor(null)}
        onContextMenu={(e) => e.preventDefault()}
      >
        {cursor && (
          <div
            className={classes.brush}
            style={{
              left: cursor.x - brush / 2,
              top: cursor.y - brush / 2,
              width: brush,
              height: brush,
            }}
          />
        )}
      </div>
    </>
  );
}
