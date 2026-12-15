import {
  ActionIcon,
  Button,
  Center,
  Group,
  Loader,
  SegmentedControl,
  Stack,
  Text,
  Title,
  Tooltip,
} from '@mantine/core';
import { notifications } from '@mantine/notifications';
import { IconChevronDown, IconChevronUp, IconPhoto } from '@tabler/icons-react';
import { lazy, Suspense, useEffect, useState } from 'react';
import { useTranslation } from 'react-i18next';
import { useNavigate, useParams } from 'react-router';

import { useProjectEvents } from '@/api/events';
import {
  useCancelJob,
  useFrames,
  useMeteors,
  useProject,
  useResults,
  useScenario,
  useSetTemplate,
} from '@/api/queries';
import type { StepInfo, StepStatus } from '@/api/types';
import { neighbour } from '@/features/frames/frameModel';
import { FramesPanel } from '@/features/frames/FramesPanel';
import { useFrameShortcuts } from '@/features/frames/useFrameShortcuts';
import { LogPanel } from '@/features/logs/LogPanel';
import { JobProgress } from '@/features/pipeline/JobProgress';
import { PipelineBar } from '@/features/pipeline/PipelineBar';
import { PreviewViewer } from '@/features/viewer/PreviewViewer';
import { errorMessage } from '@/i18n';
import { readLocal, writeLocal } from '@/lib/storage';
import { type ActiveJob, useEventStore } from '@/stores/eventStore';
import { useLogFilterStore } from '@/stores/logFilterStore';
import { useMaskEditStore } from '@/stores/maskEditStore';

import { ProjectHeader } from './ProjectHeader';
import classes from './ProjectPage.module.css';
import { StatusBanner } from './StatusBanner';
import { StepPanel } from './StepPanel';

// 查看器（OpenSeadragon）与图表（ECharts）体积较大，按需加载
const FrameViewer = lazy(() => import('@/features/frames/FrameViewer'));
const QualityChart = lazy(() => import('@/features/frames/QualityChart'));
const ResultView = lazy(() => import('@/features/results/ResultView'));
const PanoramaEditor = lazy(() => import('@/features/results/PanoramaEditor'));
const CheckView = lazy(() => import('@/features/check/CheckView'));
const MeteorView = lazy(() => import('@/features/meteors/MeteorView'));

type CenterView = 'frame' | 'quality' | 'check' | 'meteors' | 'result' | 'panorama' | 'preview';
const CENTER_VIEWS: readonly CenterView[] = [
  'frame',
  'quality',
  'check',
  'meteors',
  'result',
  'panorama',
  'preview',
];
const SHOW_STARS_KEY = 'tks.viewer.showStars';
const SHOW_MASK_KEY = 'tks.viewer.showMask';

export function ProjectPage() {
  const { projectId = '' } = useParams();
  const { t } = useTranslation();
  const navigate = useNavigate();
  const project = useProject(projectId);
  useProjectEvents(project.isSuccess ? projectId : undefined);

  const liveStatus = useEventStore((s) => s.liveStatus);
  const progress = useEventStore((s) => s.progress);
  const storeJob = useEventStore((s) => s.activeJob);
  const lastSeq = useEventStore((s) => s.lastSeq);
  const resultCompletion = useEventStore((s) =>
    s.projectId === projectId ? s.resultCompletion : null,
  );
  // 重新打开正在运行的项目时恢复追踪；缓存概要刷新完成前不登记旧任务。
  const serverJob = project.data?.active_job;
  useEffect(() => {
    if (project.isFetchedAfterMount && !project.isFetching && serverJob) {
      useEventStore.getState().trackResultJob(projectId, serverJob);
    }
  }, [projectId, project.isFetchedAfterMount, project.isFetching, serverJob]);
  const cancel = useCancelJob(projectId);
  const [selected, setSelected] = useState<string | null>(null);
  const logsOpen = useLogFilterStore((s) => s.open);
  const setLogsOpen = useLogFilterStore((s) => s.setOpen);
  const hasFrames = project.data?.steps.some((s) => s.operator === 'ingest') ?? false;
  const hasResult = project.data?.steps.some((s) => s.operator === 'stack_sky') ?? false;
  const hasMeteors = project.data?.steps.some((s) => s.operator === 'meteor_detect') ?? false;
  const results = useResults(projectId, hasResult && resultCompletion !== null);
  const frames = useFrames(projectId, hasFrames);
  const meteors = useMeteors(projectId, hasMeteors);
  const scenario = useScenario(projectId, hasFrames);
  const setTemplate = useSetTemplate(projectId);
  const [frameId, setFrameId] = useState<string | null>(null);
  const review = project.data?.steps.find(
    (step) => (liveStatus[step.id] ?? step.status) === 'needs_review',
  );
  const checkpoint = review ? `${review.id}:${review.cache_key}` : null;
  const reviewView: CenterView | null = review
    ? review.operator === 'scenario'
      ? 'check'
      : review.operator === 'align'
        ? 'quality'
        : review.operator === 'meteor_detect'
          ? 'meteors'
          : 'frame'
    : null;
  const [viewChoice, setViewChoice] = useState<{
    projectId: string;
    value: CenterView;
    checkpoint: string | null;
    completion: string | null;
  } | null>(null);
  const finalStep = ['meteor_paste', 'compose', 'stack_sky']
    .map((operator) => project.data?.steps.find((s) => s.operator === operator))
    .find((step) => step !== undefined);
  const resultReady =
    resultCompletion !== null &&
    !serverJob &&
    !storeJob &&
    project.data?.steps.every((s) => s.status === 'done' || s.status === 'cached') &&
    results.data?.image?.fresh &&
    results.data.image.key === finalStep?.cache_key;
  // 只在新完成结果可用时选择一次。把完成 ID 保存在选择中，后续刷新不会夺走用户的视图。
  if (
    resultReady &&
    (viewChoice?.projectId !== projectId || viewChoice.completion !== resultCompletion)
  ) {
    setViewChoice({ projectId, value: 'result', checkpoint, completion: resultCompletion });
  }
  const view =
    viewChoice?.projectId === projectId && viewChoice.checkpoint === checkpoint
      ? viewChoice.value
      : reviewView;
  const setView = (value: CenterView) =>
    setViewChoice({ projectId, value, checkpoint, completion: resultCompletion });
  const [showStars, setShowStars] = useState(() => readLocal(SHOW_STARS_KEY) === 'true');
  const [maskChoice, setMaskChoice] = useState(() => ({
    value: readLocal(SHOW_MASK_KEY) === 'true',
    checkpoint: null as string | null,
  }));
  const showMask =
    maskChoice.checkpoint === checkpoint
      ? maskChoice.value
      : review?.operator === 'segment' || maskChoice.value;
  const setShowMask = (value: boolean) => setMaskChoice({ value, checkpoint });

  // 帧检查状态（hooks 必须在下方提前返回之前调用）
  const frameList = frames.data;
  const currentFrame =
    frameList?.frames.find((f) => f.id === frameId) ?? frameList?.frames[0] ?? undefined;
  const centerView: CenterView = view ?? (hasFrames ? 'frame' : 'preview');
  const stepFrame = (step: number) => {
    const next = neighbour(frameList?.frames ?? [], currentFrame?.id ?? null, step);
    if (next) setFrameId(next);
  };
  const selectFrame = (id: string) => {
    setFrameId(id);
    if (centerView === 'preview') setView('frame');
  };
  const toggleStars = () => {
    writeLocal(SHOW_STARS_KEY, String(!showStars));
    setShowStars(!showStars);
  };
  const toggleMask = () => {
    writeLocal(SHOW_MASK_KEY, String(!showMask));
    setShowMask(!showMask);
  };
  const setMaskEditing = useMaskEditStore((s) => s.setActive);
  const editMask = () => {
    setView('frame');
    setMaskEditing(true);
  };
  const showMaskOnFrame = () => {
    setView('frame');
    writeLocal(SHOW_MASK_KEY, 'true');
    setShowMask(true);
  };
  const goToFrame = (id: string) => {
    setFrameId(id);
    setView('frame');
  };
  const { update: updateSelection, toggleGroundFrame } = useFrameShortcuts({
    projectId,
    list: frameList,
    frame: currentFrame,
    onNavigate: stepFrame,
    onToggleStars: toggleStars,
    onToggleMask: toggleMask,
    // 流星视图里方向键用于在候选间移动
    enabled: hasFrames && centerView !== 'preview' && centerView !== 'meteors',
  });

  if (project.isPending) {
    return (
      <Center h="100vh">
        <Loader />
      </Center>
    );
  }
  if (project.isError) {
    return (
      <Center h="100vh">
        <Stack align="center">
          <Title order={3}>{t('project.notOpen')}</Title>
          <Text c="dimmed">{t('project.notOpenBody')}</Text>
          <Button onClick={() => void navigate('/')}>{t('project.backHome')}</Button>
        </Stack>
      </Center>
    );
  }

  const summary = project.data;
  // 事件流回放完成前以概要为准，之后以实时事件为准
  const activeJob: ActiveJob | null =
    lastSeq > 0
      ? storeJob
      : summary.active_job
        ? { id: summary.active_job.id, plan: summary.active_job.plan }
        : null;
  const statusOf = (step: StepInfo): StepStatus => liveStatus[step.id] ?? step.status;
  const selectedStep =
    summary.steps.find((s) => s.id === selected) ??
    review ??
    summary.steps.find((s) => statusOf(s) === 'idle' || statusOf(s) === 'stale') ??
    summary.steps.at(-1);

  const onCancel = () => {
    if (!activeJob) return;
    cancel.mutate(activeJob.id, {
      onError: (error) => notifications.show({ color: 'red', message: errorMessage(t, error) }),
    });
  };

  return (
    <div className={classes.shell}>
      <header className={classes.header}>
        <ProjectHeader
          summary={summary}
          running={activeJob !== null}
          selectedStep={selectedStep?.id ?? null}
        />
      </header>

      <aside className={classes.left}>
        {hasFrames ? (
          <FramesPanel
            projectId={projectId}
            frames={frameList}
            loading={frames.isPending}
            selected={currentFrame?.id ?? null}
            onSelect={selectFrame}
            running={activeJob !== null}
            steps={summary.steps}
          />
        ) : (
          <Stack align="center" gap={4} mt="xl">
            <IconPhoto size={32} stroke={1} color="var(--mantine-color-dimmed)" />
            <Text size="xs" c="dimmed" ta="center">
              {t('frames.empty')}
            </Text>
          </Stack>
        )}
      </aside>

      <main className={classes.center}>
        <div className={classes.centerTabs}>
          <SegmentedControl
            size="xs"
            value={centerView}
            onChange={(v) => {
              setView(v as CenterView);
              // 让方向键回到帧切换，而不是在视图按钮间移动
              (document.activeElement as HTMLElement | null)?.blur();
            }}
            data={CENTER_VIEWS.filter((v) =>
              tabAvailable(v, { hasFrames, hasResult, hasMeteors }),
            ).map((v) => ({
              value: v,
              label: v === 'panorama' ? t('panorama.title') : t(`viewer.tabs.${v}`),
            }))}
          />
        </div>
        <div className={classes.banner}>
          <StatusBanner
            projectId={projectId}
            steps={summary.steps}
            statusOf={statusOf}
            running={activeJob !== null}
            onSelectStep={(id) => {
              setSelected(id);
              setView('preview');
            }}
            onSelectFrame={goToFrame}
            onEditMask={editMask}
            onShowQuality={() => setView('quality')}
            onShowMeteors={() => setView('meteors')}
          />
        </div>
        <div className={classes.centerBody}>
          <Suspense
            fallback={
              <Center h="100%">
                <Loader size="sm" />
              </Center>
            }
          >
            {centerView === 'frame' && frameList ? (
              <FrameViewer
                projectId={projectId}
                running={activeJob !== null}
                list={frameList}
                frame={currentFrame}
                onNavigate={stepFrame}
                showStars={showStars}
                onToggleStars={toggleStars}
                showMask={showMask}
                onToggleMask={toggleMask}
                onSelectionChange={updateSelection}
                onToggleGround={toggleGroundFrame}
              />
            ) : centerView === 'quality' && frameList ? (
              <QualityChart
                list={frameList}
                selected={currentFrame?.id ?? null}
                onSelect={(id) => setFrameId(id)}
              />
            ) : centerView === 'check' ? (
              <CheckView
                steps={summary.steps}
                statusOf={statusOf}
                list={frameList}
                meteors={meteors.data}
                scenario={scenario.data}
                switchingTemplate={setTemplate.isPending}
                onSwitchTemplate={(template) =>
                  setTemplate.mutate(template, {
                    onError: (error) =>
                      notifications.show({ color: 'red', message: errorMessage(t, error) }),
                  })
                }
                onEditMask={editMask}
                onShowMask={showMaskOnFrame}
                onShowQuality={() => setView('quality')}
                onShowMeteors={() => setView('meteors')}
                onSelectFrame={goToFrame}
              />
            ) : centerView === 'meteors' ? (
              <MeteorView projectId={projectId} onSelectFrame={goToFrame} />
            ) : centerView === 'panorama' ? (
              <PanoramaEditor
                projectId={projectId}
                onClose={() => setView(hasResult ? 'result' : 'frame')}
              />
            ) : centerView === 'result' ? (
              <ResultView
                key={`${projectId}:${viewChoice?.completion ?? ''}`}
                projectId={projectId}
                stackStepId={summary.steps.find((s) => s.operator === 'stack_sky')?.id ?? null}
              />
            ) : (
              <PreviewViewer
                step={selectedStep}
                projectId={projectId}
                running={activeJob !== null}
              />
            )}
          </Suspense>
        </div>
      </main>

      <aside className={classes.right}>
        {selectedStep ? (
          <StepPanel
            key={selectedStep.id}
            projectId={projectId}
            step={selectedStep}
            status={statusOf(selectedStep)}
          />
        ) : (
          <Text size="sm" c="dimmed">
            {t('panel.selectStep')}
          </Text>
        )}
      </aside>

      <section className={classes.bottom}>
        <Group justify="space-between" wrap="nowrap" gap="sm">
          <PipelineBar
            steps={summary.steps}
            statusOf={statusOf}
            progress={progress}
            selected={selectedStep?.id ?? null}
            onSelect={setSelected}
          />
          <Tooltip label={t('logs.title')}>
            <ActionIcon
              variant="subtle"
              onClick={() => setLogsOpen(!logsOpen)}
              aria-label={t('logs.title')}
              aria-expanded={logsOpen}
            >
              {logsOpen ? <IconChevronDown size={18} /> : <IconChevronUp size={18} />}
            </ActionIcon>
          </Tooltip>
        </Group>
        <JobProgress
          job={activeJob}
          steps={summary.steps}
          statusOf={statusOf}
          progress={progress}
          onCancel={onCancel}
          cancelling={cancel.isPending}
        />
        {logsOpen && (
          <div className={classes.logs}>
            <LogPanel projectId={projectId} steps={summary.steps} onSelectFrame={selectFrame} />
          </div>
        )}
      </section>
    </div>
  );
}

function tabAvailable(
  view: CenterView,
  has: { hasFrames: boolean; hasResult: boolean; hasMeteors: boolean },
): boolean {
  switch (view) {
    case 'preview':
      return true;
    case 'result':
      return has.hasResult;
    case 'meteors':
      return has.hasMeteors;
    default:
      return has.hasFrames;
  }
}
