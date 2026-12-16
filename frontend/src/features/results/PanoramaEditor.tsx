import {
  Alert,
  Badge,
  Button,
  Center,
  Group,
  Loader,
  NumberInput,
  ScrollArea,
  Select,
  Slider,
  Stack,
  Text,
} from '@mantine/core';
import { useEffect, useEffectEvent, useState } from 'react';
import { useTranslation } from 'react-i18next';

import {
  useBuildPanorama,
  useCancelJob,
  useDiagnosePanoramaGain,
  usePanorama,
  usePanoramaOutput,
  usePreviewJob,
  useRenderPanorama,
} from '@/api/queries';
import { withToken } from '@/api/token';
import type { PanoramaJob, PanoramaSettings, PanoramaView } from '@/api/types';
import { errorMessage } from '@/i18n';
import { useEventStore } from '@/stores/eventStore';

interface Props {
  projectId: string;
  onClose: () => void;
}

const DEFAULT_VIEW: PanoramaView = {
  mode: 'view',
  projection: 'rectilinear',
  width: 4096,
  height: 2730,
  fov_degrees: 100,
  time_seconds: 0,
  ground_frame: null,
};

/** 天空缓存与取景独立；播放逐帧请求后端代理渲染，正式输出才使用自定义全尺寸。 */
export function PanoramaEditor({ projectId, onClose }: Props) {
  const { t } = useTranslation();
  const info = usePanorama(projectId);
  const build = useBuildPanorama(projectId);
  const diagnose = useDiagnosePanoramaGain(projectId);
  const render = useRenderPanorama(projectId);
  const cancel = useCancelJob(projectId);
  const [draft, setDraft] = useState<PanoramaSettings | null>(null);
  const [submission, setSubmission] = useState<PanoramaJob | null>(null);
  const [playing, setPlaying] = useState(false);
  const [format, setFormat] = useState<'png16' | 'tiff16'>('png16');
  const [exportSignature, setExportSignature] = useState<string | null>(null);
  const job = usePreviewJob(projectId, submission?.job.id ?? null);
  const active = useEventStore((s) => s.activeJob);
  const currentJob = job.data ?? submission?.job;
  const ownRunning = Boolean(currentJob && !currentJob.finished_at);
  const busy =
    build.isPending || render.isPending || diagnose.isPending || ownRunning || active !== null;
  const done = currentJob?.status === 'done';
  const output = usePanoramaOutput(projectId, done ? (submission?.preview_key ?? null) : null);
  const exported = usePanoramaOutput(
    projectId,
    done && exportSignature ? (submission?.cache_key ?? null) : null,
  );
  const diagnostic = info.data?.gain_diagnostic;
  const diagnosticFiles = usePanoramaOutput(projectId, info.data?.gain_diagnostic_key ?? null);
  const current = draft ??
    info.data?.settings ?? { max_frames: 1, fusion: 'select', view: DEFAULT_VIEW };
  const view = { ...DEFAULT_VIEW, ...current.view };
  const atlasDirty =
    (current.photometric ?? 'offset') !== (info.data?.settings.photometric ?? 'offset') ||
    (current.max_frames ?? 1) !== (info.data?.settings.max_frames ?? 1) ||
    (current.fusion ?? 'select') !== (info.data?.settings.fusion ?? 'select') ||
    (current.focal_35mm ?? 0) !== (info.data?.settings.focal_35mm ?? 0);
  const key = atlasDirty ? null : info.data?.atlas_key;
  const minimum = info.data?.time_min ?? 0;
  const maximum = info.data?.time_max ?? 0;
  const previewUrl = output.data?.preview_url ?? info.data?.preview_url;
  const signature = JSON.stringify(view);
  const change = (update: Partial<PanoramaSettings>) => setDraft({ ...current, ...update });
  const submit = (next: PanoramaView, exporting = false) => {
    if (!key || busy) return;
    setDraft({ ...current, view: next });
    setExportSignature(exporting ? JSON.stringify(next) : null);
    render.mutate(
      { atlas_key: key, view: next, export: exporting, format },
      { onSuccess: setSubmission, onError: () => setPlaying(false) },
    );
  };
  const changeView = (update: Partial<PanoramaView>) => change({ view: { ...view, ...update } });
  const advance = useEffectEvent(() => {
    if (currentJob?.status === 'failed' || currentJob?.status === 'cancelled') {
      setPlaying(false);
      return;
    }
    if (busy || !key || view.mode === 'panorama') return;
    const next = Math.min(
      maximum,
      (view.time_seconds ?? 0) + Math.max(1, (maximum - minimum) / 40),
    );
    if (next >= maximum) setPlaying(false);
    submit({ ...view, time_seconds: next });
  });
  useEffect(() => {
    if (!playing) return;
    const timer = window.setInterval(() => advance(), 300);
    return () => window.clearInterval(timer);
  }, [playing]);
  const close = () => {
    if (build.isPending || render.isPending || diagnose.isPending) return;
    if (ownRunning && currentJob) cancel.mutate(currentJob.id);
    onClose();
  };
  const failure = build.error ?? render.error ?? diagnose.error ?? job.error ?? info.error;
  return (
    <Stack h="100%" gap={0}>
      <Group px="sm" py="xs" justify="space-between">
        <Group gap="xs">
          <Text fw={600}>{t('panorama.title')}</Text>
          {key && (
            <Badge>
              {info.data?.width} × {info.data?.height}
            </Badge>
          )}
        </Group>
        <Button
          size="xs"
          variant="default"
          disabled={build.isPending || render.isPending || diagnose.isPending}
          onClick={close}
        >
          {t('panorama.close')}
        </Button>
      </Group>
      <Group align="stretch" gap={0} wrap="nowrap" style={{ flex: 1, minHeight: 0 }}>
        <ScrollArea w={300} p="sm" style={{ flexShrink: 0 }}>
          <Stack gap="sm">
            <Text size="xs" c="dimmed">
              {t('panorama.hint')}
            </Text>
            {!info.data?.available && <Alert color="yellow">{t('panorama.fixedOnly')}</Alert>}
            {!info.data?.ready && <Alert color="yellow">{t('panorama.notReady')}</Alert>}
            <NumberInput
              label={t('panorama.frames')}
              min={1}
              max={32}
              value={current.max_frames ?? 1}
              disabled={busy || current.fusion === 'graph_cut'}
              onChange={(v) => typeof v === 'number' && change({ max_frames: v })}
            />
            <NumberInput
              label={t('panorama.focal')}
              min={0}
              max={2000}
              value={current.focal_35mm ?? 0}
              disabled={busy}
              onChange={(v) => typeof v === 'number' && change({ focal_35mm: v })}
            />
            <Select
              label={t('panorama.fusion')}
              value={current.fusion ?? 'select'}
              disabled={busy}
              data={[
                { value: 'select', label: t('panorama.select') },
                { value: 'graph_cut', label: t('panorama.graphCut') },
                { value: 'feather', label: t('panorama.feather') },
              ]}
              onChange={(v) => {
                if (v === 'graph_cut') change({ fusion: v, max_frames: 1 });
                else if (v === 'select' || v === 'feather') change({ fusion: v });
              }}
            />
            {current.fusion === 'graph_cut' && (
              <Text size="xs" c="dimmed">
                {t('panorama.graphCutHint')}
              </Text>
            )}
            {key && info.data?.seam_partial && (
              <Text size="xs" c="dimmed">
                {t('panorama.graphCutPartial')}
              </Text>
            )}
            <Select
              label={t('panorama.photometric')}
              value={current.photometric ?? 'offset'}
              disabled={busy}
              data={[
                { value: 'offset', label: t('panorama.matchBackground') },
                { value: 'quadratic', label: t('panorama.matchSpatial') },
                { value: 'shared', label: t('panorama.matchShared') },
                { value: 'none', label: t('panorama.originalBackground') },
              ]}
              onChange={(v) =>
                (v === 'offset' || v === 'none' || v === 'quadratic' || v === 'shared') &&
                change({ photometric: v })
              }
            />
            <Button
              disabled={!info.data?.ready || busy}
              loading={build.isPending || (ownRunning && currentJob?.target === 'pano_atlas')}
              onClick={() => {
                setPlaying(false);
                setExportSignature(null);
                build.mutate(current, { onSuccess: setSubmission });
              }}
            >
              {t(key ? 'panorama.rebuild' : 'panorama.build')}
            </Button>
            {key && (
              <Text size="xs">
                {t('panorama.coverage', {
                  percent: ((info.data?.valid_fraction ?? 0) * 100).toFixed(1),
                  rms: info.data?.rms_px?.toFixed(2),
                  skipped: info.data?.skipped_frames ?? 0,
                })}
              </Text>
            )}
            {key && current.photometric !== 'none' && (
              <Text size="xs" c="dimmed">
                {t(
                  info.data?.photometry_model === 'constant_headroom'
                    ? 'panorama.sharedConstant'
                    : info.data?.photometry_shared_fallback
                      ? 'panorama.sharedFallback'
                      : info.data?.photometry_model === 'shared'
                        ? 'panorama.sharedApplied'
                        : info.data?.photometry_spatial_fallback
                          ? 'panorama.spatialFallback'
                          : info.data?.photometry_model === 'quadratic'
                            ? 'panorama.spatialApplied'
                            : info.data?.photometry_applied
                              ? 'panorama.photometricApplied'
                              : 'panorama.photometricSkipped',
                )}
              </Text>
            )}
            {key && (info.data?.photometry_output_scale ?? 1) !== 1 && (
              <Text size="xs" c="dimmed">
                {t('panorama.sharedExposure', {
                  scale: (info.data?.photometry_output_scale ?? 1).toFixed(4),
                })}
              </Text>
            )}
            {key && info.data?.photometry_regional_preview_url && (
              <details>
                <summary>{t('panorama.regionalShow')}</summary>
                <Text size="xs" c="dimmed">
                  {t('panorama.regionalStats', {
                    supported: info.data.photometry_regional_supported ?? 0,
                    unsupported: info.data.photometry_regional_unsupported ?? 0,
                    worsened: info.data.photometry_regional_worsened ?? 0,
                  })}
                </Text>
                <Text size="xs" c="dimmed">
                  {t('panorama.boundaryStats', {
                    supported: info.data.photometry_boundary_supported ?? 0,
                    unsupported: info.data.photometry_boundary_unsupported ?? 0,
                    worsened: info.data.photometry_boundary_worsened ?? 0,
                  })}
                </Text>
                {(info.data.photometry_boundary_candidate_limited ?? 0) +
                  (info.data.photometry_boundary_sampling_limited ?? 0) >
                  0 && (
                  <Text size="xs" c="dimmed">
                    {t('panorama.boundaryLimits', {
                      candidate: info.data.photometry_boundary_candidate_limited ?? 0,
                      sampling: info.data.photometry_boundary_sampling_limited ?? 0,
                    })}
                  </Text>
                )}
                <img
                  src={withToken(info.data.photometry_regional_preview_url)}
                  alt={t('panorama.regionalImage')}
                  loading="lazy"
                  style={{ width: '100%' }}
                />
                <Text size="xs" c="dimmed">
                  {t('panorama.regionalHint')}
                </Text>
                <Text size="xs" c="dimmed">
                  {t('panorama.regionalCoordinates')}
                </Text>
                <Text size="xs" c="dimmed">
                  {t('panorama.boundaryHint')}
                </Text>
              </details>
            )}
            {key && (info.data?.photometry_shadow_limited ?? 0) > 0 && (
              <Text size="xs" c="dimmed">
                {t('panorama.shadowProtected', { count: info.data?.photometry_shadow_limited })}
              </Text>
            )}
            <Button
              variant="default"
              disabled={!info.data?.ready || busy || atlasDirty}
              loading={diagnose.isPending || (ownRunning && currentJob?.target === 'pano_gain')}
              onClick={() => {
                setPlaying(false);
                setExportSignature(null);
                diagnose.mutate(undefined, { onSuccess: setSubmission });
              }}
            >
              {t('panorama.diagnoseGain')}
            </Button>
            <Text size="xs" c="dimmed">
              {t('panorama.diagnoseHint')}
            </Text>
            {diagnostic && (
              <Alert
                color={diagnostic.fit.accepted ? 'blue' : 'yellow'}
                title={t('panorama.diagnoseResult')}
              >
                <Stack gap="xs">
                  <Text size="xs">
                    {t(`panorama.gainReason_${diagnostic.fit.reason ?? 'insufficient_stars'}`)}
                  </Text>
                  <Text size="xs">
                    {t('panorama.diagnoseStats', {
                      train: diagnostic.fit.train_stars ?? 0,
                      test: diagnostic.fit.validation_stars ?? 0,
                    })}
                  </Text>
                  {diagnostic.growth_filter === 'noise_chi2' && (
                    <Text size="xs">
                      {t('panorama.diagnoseNoise', {
                        count: diagnostic.fit.noise_consistent_stars ?? 0,
                        unstable: diagnostic.fit.unstable_stars ?? 0,
                      })}
                    </Text>
                  )}
                  {diagnostic.fit.fitted && (
                    <Text size="xs">
                      {t('panorama.diagnoseError', {
                        before: ((diagnostic.fit.before ?? 0) * 100).toFixed(2),
                        after: ((diagnostic.fit.after ?? 0) * 100).toFixed(2),
                        min: (diagnostic.fit.gain_min ?? 1).toFixed(3),
                        max: (diagnostic.fit.gain_max ?? 1).toFixed(3),
                      })}
                    </Text>
                  )}
                  {info.data?.gain_preview_url && (
                    <img
                      src={withToken(info.data.gain_preview_url)}
                      alt={t('panorama.diagnoseImage')}
                      style={{ width: '100%' }}
                    />
                  )}
                  <Text size="xs">{t('panorama.diagnoseImageHint')}</Text>
                  {diagnosticFiles.data?.exports?.map((file) => (
                    <Button
                      key={file.name}
                      component="a"
                      href={withToken(file.url)}
                      download
                      size="compact-xs"
                      variant="subtle"
                    >
                      {t('panorama.download', { name: file.name })}
                    </Button>
                  ))}
                </Stack>
              </Alert>
            )}
            <Select
              label={t('panorama.mode')}
              value={view.mode}
              disabled={busy}
              data={[
                { value: 'view', label: t('panorama.view') },
                { value: 'panorama', label: t('panorama.full') },
              ]}
              onChange={(v) => {
                if (v === 'view' || v === 'panorama') {
                  setPlaying(false);
                  changeView({ mode: v });
                }
              }}
            />
            {view.mode === 'view' && (
              <>
                <Select
                  label={t('panorama.projection')}
                  value={view.projection}
                  disabled={busy}
                  data={[
                    { value: 'rectilinear', label: t('panorama.rectilinear') },
                    { value: 'cylindrical', label: t('panorama.cylindrical') },
                    { value: 'equirectangular', label: t('panorama.equirectangular') },
                  ]}
                  onChange={(v) => {
                    if (v === 'rectilinear' || v === 'cylindrical' || v === 'equirectangular')
                      changeView({
                        projection: v,
                        fov_degrees: Math.min(
                          view.fov_degrees ?? 100,
                          v === 'rectilinear' ? 170 : 360,
                        ),
                      });
                  }}
                />
                <NumberInput
                  label={t('panorama.fov')}
                  min={5}
                  max={view.projection === 'rectilinear' ? 179 : 360}
                  value={view.fov_degrees}
                  disabled={busy}
                  onChange={(v) => typeof v === 'number' && changeView({ fov_degrees: v })}
                />
                <NumberInput
                  label={t('panorama.yaw')}
                  min={-180}
                  max={180}
                  value={view.yaw_degrees ?? 0}
                  disabled={busy}
                  onChange={(v) => typeof v === 'number' && changeView({ yaw_degrees: v })}
                />
                <NumberInput
                  label={t('panorama.pitch')}
                  min={-90}
                  max={90}
                  value={view.pitch_degrees ?? 0}
                  disabled={busy}
                  onChange={(v) => typeof v === 'number' && changeView({ pitch_degrees: v })}
                />
                <Select
                  label={t('panorama.ground')}
                  value={view.ground_frame ?? 'none'}
                  disabled={busy || !key}
                  searchable
                  data={[
                    { value: 'none', label: t('panorama.noGround') },
                    ...(info.data?.frames ?? []).map((f) => ({ value: f.id, label: f.name })),
                  ]}
                  onChange={(v) => changeView({ ground_frame: v === 'none' ? null : v })}
                />
              </>
            )}
            <Group grow>
              <NumberInput
                label={t('panorama.width')}
                min={128}
                max={65536}
                value={view.width}
                disabled={busy}
                onChange={(v) => typeof v === 'number' && changeView({ width: v })}
              />
              <NumberInput
                label={t('panorama.height')}
                min={128}
                max={65536}
                value={view.height}
                disabled={busy}
                onChange={(v) => typeof v === 'number' && changeView({ height: v })}
              />
            </Group>
            <Button
              variant="light"
              disabled={!key || busy}
              onClick={() => {
                setPlaying(false);
                submit(view);
              }}
            >
              {t('panorama.preview')}
            </Button>
            <Select
              label={t('panorama.format')}
              value={format}
              disabled={busy}
              data={[
                { value: 'png16', label: 'PNG 16-bit RGBA' },
                { value: 'tiff16', label: 'BigTIFF 16-bit RGBA' },
              ]}
              onChange={(v) => (v === 'png16' || v === 'tiff16') && setFormat(v)}
            />
            <Button
              disabled={!key || busy}
              onClick={() => {
                setPlaying(false);
                submit(view, true);
              }}
            >
              {t('panorama.export')}
            </Button>
            {exportSignature === signature &&
              exported.data?.exports?.map((file) => (
                <Button
                  key={file.name}
                  component="a"
                  variant="default"
                  size="xs"
                  href={withToken(file.url)}
                  download={file.name}
                >
                  {t('panorama.download', { name: file.name })}
                </Button>
              ))}
            <Text size="xs" c="dimmed">
              {t('panorama.limits')}
            </Text>
            {failure && (
              <Alert color="red" role="alert">
                {errorMessage(t, failure)}
              </Alert>
            )}
            {currentJob?.status === 'failed' && (
              <Alert color="red" role="alert">
                {currentJob.error ?? t('panorama.failed')}
              </Alert>
            )}
            {ownRunning && currentJob && (
              <Button
                variant="default"
                size="xs"
                onClick={() => {
                  setPlaying(false);
                  cancel.mutate(currentJob.id);
                }}
              >
                {t('panorama.cancel')}
              </Button>
            )}
          </Stack>
        </ScrollArea>
        <Stack gap="xs" p="sm" style={{ flex: 1, minWidth: 0 }}>
          <Center
            style={{
              flex: 1,
              minHeight: 200,
              position: 'relative',
              background: 'var(--mantine-color-dark-8)',
            }}
          >
            {previewUrl ? (
              <img
                src={withToken(previewUrl)}
                alt={t('panorama.image')}
                style={{
                  maxWidth: '100%',
                  maxHeight: '100%',
                  objectFit: 'contain',
                  position: 'absolute',
                }}
              />
            ) : (
              <Text c="dimmed">{t('panorama.empty')}</Text>
            )}
            {busy && <Loader size="sm" style={{ zIndex: 1 }} />}
          </Center>
          {output.data?.valid_fraction !== undefined && output.data.valid_fraction !== null && (
            <Text size="xs">
              {t('panorama.viewCoverage', {
                percent: (output.data.valid_fraction * 100).toFixed(1),
              })}
            </Text>
          )}
          <Text size="sm">
            {t('panorama.time', { minutes: ((view.time_seconds ?? 0) / 60).toFixed(1) })}
            {info.data?.epoch_label ? ` · ${info.data.epoch_label}` : ''}
          </Text>
          <Slider
            min={minimum}
            max={Math.max(minimum + 1, maximum)}
            step={Math.max(1, (maximum - minimum) / 200)}
            value={view.time_seconds ?? 0}
            disabled={!key || maximum <= minimum || view.mode === 'panorama' || busy}
            onChange={(v) => changeView({ time_seconds: v })}
            onChangeEnd={(v) => {
              setPlaying(false);
              submit({ ...view, time_seconds: v });
            }}
            thumbLabel={t('panorama.timeline')}
          />
          <Group>
            <Button
              variant="default"
              size="xs"
              disabled={!key || maximum <= minimum || view.mode === 'panorama'}
              onClick={() => {
                if (!playing && (view.time_seconds ?? 0) >= maximum)
                  changeView({ time_seconds: minimum });
                setPlaying(!playing);
              }}
            >
              {t(playing ? 'panorama.pause' : 'panorama.play')}
            </Button>
            <Text size="xs" c="dimmed">
              {t('panorama.timelineHint')}
            </Text>
          </Group>
        </Stack>
      </Group>
    </Stack>
  );
}

export default PanoramaEditor;
