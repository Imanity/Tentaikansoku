// DeepZoomImage 向子组件（叠加层）提供视口变换与缩放平移。
import { createContext, use } from 'react';

export interface OverlayTransform {
  /** 图像左上角在元素中的位置（像素）。 */
  x: number;
  y: number;
  /** 图像像素 → 屏幕像素的缩放。 */
  scale: number;
  /** 显示图尺寸（像素）。 */
  width: number;
  height: number;
}

export interface OverlayContext {
  transform: OverlayTransform;
  /** 以元素坐标 ``(x, y)`` 为中心缩放。 */
  zoomAt: (factor: number, x: number, y: number) => void;
  /** 让画面跟随指针移动 ``(dx, dy)`` 屏幕像素。 */
  panBy: (dx: number, dy: number) => void;
}

export const ViewerOverlay = createContext<OverlayContext | null>(null);

/** 在 DeepZoomImage 的子组件中取得视口变换；图像尚未打开时为 null。 */
export function useViewerOverlay(): OverlayContext | null {
  return use(ViewerOverlay);
}
