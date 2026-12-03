import OpenSeadragon from 'openseadragon';
import { type ReactNode, type RefObject, useEffect, useMemo, useRef, useState } from 'react';

import type { StarsInfo } from '@/api/types';

import classes from './DeepZoomImage.module.css';
import { type OverlayContext, type OverlayTransform, ViewerOverlay } from './viewerOverlay';

export interface ViewerApi {
  zoomBy: (factor: number) => void;
  home: () => void;
  oneToOne: () => void;
  focusRegion: (region: { x: number; y: number; width: number; height: number }) => void;
}

interface DeepZoomImageProps {
  /** 图像 URL（已附加令牌）。切换时保持当前缩放与位置，便于逐帧闪烁比较。 */
  url: string;
  /** image：单张图片（客户端建金字塔）；dzi：服务端 DZI 瓦片（全分辨率大图）。 */
  source?: 'image' | 'dzi';
  /** 全分辨率宽度：星表坐标是全分辨率的，显示图是代理分辨率。 */
  fullWidth: number;
  stars?: StarsInfo | undefined;
  /** 与显示图同尺寸的半透明叠加图（如天空蒙版），随视口一起缩放平移。 */
  overlayUrl?: string | undefined;
  apiRef?: RefObject<ViewerApi | null>;
  /** 额外的叠加层（如蒙版笔刷编辑），通过 useViewerOverlay() 取得视口变换与缩放平移。 */
  children?: ReactNode;
  label: string;
}

/** OpenSeadragon 大图查看（缩放 / 平移）+ 星点 SVG 叠加层。 */
export function DeepZoomImage({
  url,
  source = 'image',
  fullWidth,
  stars,
  overlayUrl,
  apiRef,
  children,
  label,
}: DeepZoomImageProps) {
  const containerRef = useRef<HTMLDivElement>(null);
  const viewerRef = useRef<OpenSeadragon.Viewer | null>(null);
  const [transform, setTransform] = useState<OverlayTransform | null>(null);

  useEffect(() => {
    const element = containerRef.current;
    if (!element) return;
    const viewer = OpenSeadragon({
      element,
      showNavigationControl: false,
      animationTime: 0.25,
      maxZoomPixelRatio: 6,
      visibilityRatio: 0.5,
      imageSmoothingEnabled: false, // 放大时看清单个像素（星点形状）
      gestureSettingsMouse: { clickToZoom: false, dblClickToZoom: true },
    });
    viewerRef.current = viewer;

    const update = () => {
      const item = viewer.world.getItemAt(0);
      if (!item) return;
      const size = item.getContentSize();
      const p0 = item.imageToViewerElementCoordinates(new OpenSeadragon.Point(0, 0));
      const p1 = item.imageToViewerElementCoordinates(new OpenSeadragon.Point(size.x, 0));
      const scale = (p1.x - p0.x) / size.x;
      setTransform({ x: p0.x, y: p0.y, scale, width: size.x, height: size.y });
    };
    for (const name of ['open', 'animation', 'resize', 'update-viewport'] as const) {
      viewer.addHandler(name, update);
    }
    viewer.world.addHandler('add-item', update);

    if (apiRef) {
      apiRef.current = {
        zoomBy: (factor) => viewer.viewport.zoomBy(factor),
        home: () => viewer.viewport.goHome(),
        oneToOne: () =>
          viewer.viewport.zoomTo(viewer.viewport.imageToViewportZoom(1), undefined, true),
        focusRegion: (region) => {
          const item = viewer.world.getItemAt(0);
          if (!item) return;
          const pad = Math.max(50, region.width * 0.4, region.height * 0.4);
          viewer.viewport.fitBounds(
            item.imageToViewportRectangle(
              region.x - pad,
              region.y - pad,
              region.width + 2 * pad,
              region.height + 2 * pad,
            ),
          );
        },
      };
    }
    return () => {
      if (apiRef) apiRef.current = null;
      viewer.destroy();
      viewerRef.current = null;
    };
  }, [apiRef]);

  useEffect(() => {
    const viewer = viewerRef.current;
    if (!viewer) return;
    // DZI 的查询参数（令牌）会被 OpenSeadragon 附加到每个瓦片请求上
    const tileSource = source === 'dzi' ? url : { type: 'image', url, buildPyramid: true };
    // 推迟到下一帧再打开：开发模式 StrictMode 会立即卸载重挂，避免向已销毁的查看器发起加载
    const handle = requestAnimationFrame(() => {
      if (viewer.world.getItemCount() === 0) {
        viewer.open({ tileSource });
      } else {
        // 新图加载完成后才替换旧图，视口保持不变
        viewer.addTiledImage({ tileSource, index: 0, replace: true });
      }
    });
    return () => cancelAnimationFrame(handle);
  }, [url, source]);

  const context = useMemo<OverlayContext | null>(() => {
    if (!transform) return null;
    return {
      transform,
      zoomAt: (factor, x, y) => {
        const viewport = viewerRef.current?.viewport;
        if (!viewport) return;
        viewport.zoomBy(factor, viewport.pointFromPixel(new OpenSeadragon.Point(x, y)));
        viewport.applyConstraints();
      },
      panBy: (dx, dy) => {
        const viewport = viewerRef.current?.viewport;
        if (!viewport) return;
        viewport.panBy(viewport.deltaPointsFromPixels(new OpenSeadragon.Point(-dx, -dy)));
      },
    };
  }, [transform]);

  const scaleToView = transform ? transform.width / fullWidth : 0;
  const circles = useMemo(() => {
    if (!stars || scaleToView === 0) return null;
    return stars.x.map((x, i) => (
      <circle
        key={i}
        cx={x * scaleToView}
        cy={(stars.y[i] ?? 0) * scaleToView}
        r={Math.max(3, (stars.fwhm[i] ?? 2) * scaleToView * 1.5)}
      />
    ));
  }, [stars, scaleToView]);

  return (
    <div className={classes.root} aria-label={label} role="img">
      <div ref={containerRef} className={classes.viewer} />
      {overlayUrl && transform && (
        <div className={classes.overlay} aria-hidden>
          <img
            src={overlayUrl}
            alt=""
            className={classes.overlayImage}
            style={{
              width: transform.width,
              transform: `translate(${transform.x}px, ${transform.y}px) scale(${transform.scale})`,
            }}
          />
        </div>
      )}
      {circles && transform && (
        <svg className={classes.overlay} aria-hidden>
          <g transform={`translate(${transform.x} ${transform.y}) scale(${transform.scale})`}>
            {circles}
          </g>
        </svg>
      )}
      <ViewerOverlay value={context}>{children}</ViewerOverlay>
    </div>
  );
}
