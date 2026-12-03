import { type KeyboardEvent, type PointerEvent, useState } from 'react';
import { useTranslation } from 'react-i18next';

import { useViewerOverlay } from '@/features/viewer/viewerOverlay';

import classes from './CompareLayer.module.css';

interface CompareLayerProps {
  /** 处理前的图（基准单帧的显示图，代理分辨率；与结果同一几何，按结果尺寸缩放）。 */
  beforeUrl: string;
  beforeLabel?: string;
  afterLabel?: string;
  ariaLabel?: string;
}

const KEY_STEP = 0.05;

/** 前后对比滑块（POST-08）：分割线左侧显示基准单帧，右侧显示结果；拖动分割线或用方向键调整。 */
export function CompareLayer({ beforeUrl, beforeLabel, afterLabel, ariaLabel }: CompareLayerProps) {
  const { t } = useTranslation();
  const context = useViewerOverlay();
  const [split, setSplit] = useState(0.5);
  const [dragging, setDragging] = useState(false);
  if (!context) return null;
  const { transform } = context;
  const left = transform.x;
  const span = transform.width * transform.scale;
  const splitX = left + split * span;

  const follow = (e: PointerEvent<HTMLDivElement>) => {
    const parent = e.currentTarget.parentElement;
    if (!parent || span <= 0) return;
    const x = e.clientX - parent.getBoundingClientRect().left;
    setSplit(Math.min(1, Math.max(0, (x - left) / span)));
  };
  const onKey = (e: KeyboardEvent<HTMLDivElement>) => {
    if (e.key === 'ArrowLeft' || e.key === 'ArrowRight') {
      e.preventDefault();
      e.stopPropagation();
      const delta = e.key === 'ArrowLeft' ? -KEY_STEP : KEY_STEP;
      setSplit((s) => Math.min(1, Math.max(0, s + delta)));
    }
  };

  return (
    <>
      <div
        className={classes.before}
        style={{ clipPath: `inset(0 calc(100% - ${splitX}px) 0 0)` }}
        aria-hidden
      >
        <img
          src={beforeUrl}
          alt=""
          className={classes.image}
          style={{
            width: transform.width,
            transform: `translate(${transform.x}px, ${transform.y}px) scale(${transform.scale})`,
          }}
        />
      </div>
      <div
        className={classes.handle}
        data-dragging={dragging || undefined}
        style={{ left: splitX }}
        role="slider"
        tabIndex={0}
        aria-label={ariaLabel ?? t('result.compare')}
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={Math.round(split * 100)}
        onPointerDown={(e) => {
          e.currentTarget.setPointerCapture(e.pointerId);
          setDragging(true);
          e.stopPropagation();
        }}
        onPointerMove={(e) => dragging && follow(e)}
        onPointerUp={() => setDragging(false)}
        onKeyDown={onKey}
      >
        <span className={classes.labelLeft}>{beforeLabel ?? t('result.before')}</span>
        <span className={classes.labelRight}>{afterLabel ?? t('result.after')}</span>
      </div>
    </>
  );
}
