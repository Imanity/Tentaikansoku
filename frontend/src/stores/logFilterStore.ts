// 日志面板的过滤条件：放在 store 里，失败提示等其他组件可以把日志定位到某个步骤。
import { create } from 'zustand';

import type { LogLevel } from '@/api/types';

interface LogFilterStore {
  minLevel: LogLevel;
  step: string;
  /** 日志抽屉是否展开。 */
  open: boolean;
  setMinLevel: (level: LogLevel) => void;
  setStep: (step: string) => void;
  setOpen: (open: boolean) => void;
  /** 展开日志并只看某个步骤的警告与错误。 */
  focusStep: (step: string) => void;
}

export const useLogFilterStore = create<LogFilterStore>()((set) => ({
  minLevel: 'info',
  step: '',
  open: true,
  setMinLevel: (minLevel) => set({ minLevel }),
  setStep: (step) => set({ step }),
  setOpen: (open) => set({ open }),
  focusStep: (step) => set({ step, minLevel: 'warning', open: true }),
}));
