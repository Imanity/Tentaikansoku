// 测试用的流星候选构造器（仅测试代码引用）。
import type { MeteorEntry } from '@/api/types';

export function candidate(id: string, extra: Partial<MeteorEntry> = {}): MeteorEntry {
  return {
    id,
    frame_id: `f${id}`,
    frame_name: `DSC_${id}.ARW`,
    frame_index: 0,
    kind: 'meteor',
    confidence: 0.9,
    accept_default: true,
    x0: 0,
    y0: 0,
    x1: 10,
    y1: 10,
    width: 3,
    snr: 10,
    peak_snr: 20,
    accepted: true,
    ...extra,
  };
}
