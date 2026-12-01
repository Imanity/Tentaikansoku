import { Stack } from '@mantine/core';
import { notifications } from '@mantine/notifications';
import { IconBan, IconEraser } from '@tabler/icons-react';
import { useTranslation } from 'react-i18next';

import { useGradientExclusions, useRunJob, useSetGradientExclusions } from '@/api/queries';
import { withToken } from '@/api/token';
import type { ExclusionStroke, ExclusionStrokeLabel } from '@/api/types';
import { MaskStrokeLayer } from '@/features/frames/MaskStrokeLayer';
import { StrokeToolbar, type ToolOption } from '@/features/frames/StrokeToolbar';
import { DeepZoomImage } from '@/features/viewer/DeepZoomImage';
import { errorMessage } from '@/i18n';
import { isDirty, useExclusionEditStore, visibleStrokes } from '@/stores/maskEditStore';

const NO_STROKES: readonly ExclusionStroke[] = [];
const TOOLS: readonly ToolOption<ExclusionStrokeLabel>[] = [
  ['exclude', IconBan],
  ['erase', IconEraser],
];

interface ExclusionEditorProps {
  projectId: string;
  /** 梯度去除步骤 ID：应用后只重算到这一步。 */
  stepId: string;
  running: boolean;
  /** 底图：梯度去除的取样预览（与合成结果同一坐标系）。 */
  imageUrl: string;
  label: string;
}

/**
 * 梯度排除区域编辑（POST-01）：在取样预览上涂抹星云、银河核心等真实的弥漫光，
 * 这些地方不参与背景取样。笔刷是项目输入，应用后只重算梯度去除。
 */
export default function ExclusionEditor({
  projectId,
  stepId,
  running,
  imageUrl,
  label,
}: ExclusionEditorProps) {
  const { t } = useTranslation();
  const store = useExclusionEditStore();
  const saved = useGradientExclusions(projectId).data?.strokes ?? NO_STROKES;
  const setStrokes = useSetGradientExclusions(projectId);
  const run = useRunJob(projectId);
  const strokes = visibleStrokes(store.draft, saved);
  const dirty = isDirty(store.draft, saved);
  const notify = (error: unknown) =>
    notifications.show({ color: 'red', message: errorMessage(t, error) });

  const apply = () => {
    if (store.draft === null || !dirty) return;
    setStrokes.mutate(store.draft, {
      onSuccess: () => {
        store.discard();
        run.mutate({ target: stepId }, { onError: notify });
      },
      onError: notify,
    });
  };

  const status = running
    ? t('maskEdit.running')
    : dirty
      ? t('maskEdit.unsaved')
      : t('exclusionEdit.saved', { count: saved.length });

  return (
    <Stack h="100%" gap={0}>
      <StrokeToolbar
        useStore={useExclusionEditStore}
        tools={TOOLS}
        toolLabel={(tool) => t(`exclusionEdit.tools.${tool}`)}
        status={status}
        applyLabel={t('exclusionEdit.apply')}
        strokeCount={strokes.length}
        dirty={dirty}
        saving={setStrokes.isPending}
        running={running}
        onUndo={() => store.undo(saved)}
        onClear={store.clear}
        onDiscard={store.discard}
        onApply={apply}
      />
      <div style={{ flex: 1, minHeight: 0 }}>
        <DeepZoomImage url={withToken(imageUrl)} fullWidth={1} label={label}>
          <MaskStrokeLayer
            strokes={strokes}
            tool={store.tool}
            radius={store.radius}
            onStroke={(stroke) => store.add(stroke, saved)}
          />
        </DeepZoomImage>
      </div>
    </Stack>
  );
}
