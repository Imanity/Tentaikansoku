import { Loader } from '@mantine/core';
import {
  IconAlertTriangle,
  IconBan,
  IconBolt,
  IconCircleCheck,
  IconCircleDashed,
  IconCircleX,
  IconClock,
  IconRefresh,
} from '@tabler/icons-react';
import type { ReactNode } from 'react';

import type { StepStatus } from '@/api/types';

interface StatusMeta {
  color: string;
  icon: (size: number) => ReactNode;
}

const META: Record<StepStatus, StatusMeta> = {
  idle: { color: 'gray', icon: (s) => <IconCircleDashed size={s} /> },
  queued: { color: 'gray', icon: (s) => <IconClock size={s} /> },
  running: { color: 'blue', icon: (s) => <Loader size={s - 2} color="blue" /> },
  done: { color: 'teal', icon: (s) => <IconCircleCheck size={s} /> },
  cached: { color: 'teal', icon: (s) => <IconBolt size={s} /> },
  needs_review: { color: 'yellow', icon: (s) => <IconAlertTriangle size={s} /> },
  failed: { color: 'red', icon: (s) => <IconCircleX size={s} /> },
  cancelled: { color: 'orange', icon: (s) => <IconBan size={s} /> },
  stale: { color: 'yellow', icon: (s) => <IconRefresh size={s} /> },
};

export function statusMeta(status: StepStatus): StatusMeta {
  return META[status];
}
