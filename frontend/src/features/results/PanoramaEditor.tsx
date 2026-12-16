import {
  Badge,
  Button,
  Center,
  Group,
  Loader,
  ScrollArea,
  SegmentedControl,
  Select,
  Slider,
  Stack,
  Switch,
  Text,
} from '@mantine/core';
import { useElementSize } from '@mantine/hooks';
import { notifications } from '@mantine/notifications';
import { type PointerEvent, type ReactNode, useEffect, useMemo, useRef, useState } from 'react';
import { useTranslation } from 'react-i18next';

import { usePanorama, usePanoramaPreview, useRunJob, useSetPanorama } from '@/api/queries';
import type { PanoramaProjection, PanoramaSettings } from '@/api/types';
import { errorMessage } from '@/i18n';
import { useEventStore } from '@/stores/eventStore';

import classes from './PanoramaEditor.module.css';

interface Props {
  projectId: string;
  onClose: () => void;
}

type Bounds = [number, number, number, number];
const PROJECTIONS: PanoramaProjection[] = [
  'stereographic',
  'equirectangular',
  'cylindrical',
  'mercator',
  'rectilinear',
  'fisheye',
  'camera',
];
const CAMERA_FRAME: Partial<PanoramaSettings> = {
  projection: 'camera',
  frame: 'camera',
  time_s: null,
  yaw_deg: 0,
  pitch_deg: 0,
  roll_deg: 0,
  scale: 1,
  crop: null,
};
const PREVIEW_DELAY_MS = 250;

/** 用于比较草稿与已保存设置（响应可能省略默认值）。 */
function normalize(s: PanoramaSettings | undefined): Required<PanoramaSettings> {
  return {
    projection: s?.projection ?? 'stereographic',
    time_s: s?.time_s ?? null,
    yaw_deg: s?.yaw_deg ?? 0,
    pitch_deg: s?.pitch_deg ?? 0,
    roll_deg: s?.roll_deg ?? 0,
    scale: s?.scale ?? 1,
    frame: s?.frame ?? 'auto',
    crop: s?.crop ?? null,
    ground: s?.ground ?? true,
  };
}

function clockLabel(seconds: number, exif: boolean): string {
  if (!exif) return `#${Math.round(seconds)}`;
  const d = new Date(seconds * 1000);
  return d.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
}

/** 防抖：拖动滑块时只为停下来的值请求预览。按值比较，传入字符串等原始值。 */
function useDebounced<T extends string | number>(value: T, delay: number): T {
  const [debounced, setDebounced] = useState(value);
  useEffect(() => {
    const timer = setTimeout(() => setDebounced(value), delay);
    return () => clearTimeout(timer);
  }, [value, delay]);
  return debounced;
}

/**
 * 结果页「全景视角」：选投影、拖时间轴看任意时刻的星空角度、校平与裁切，可只输出天空。
 * 预览是全序列天空的代理图（即时、不保存）；「应用」保存设置并从全景视角步骤起重算
 * （天空从原片重新堆栈到新视角，流星与 Hα 随之按新视角贴回）。
 */
export function PanoramaEditor({ projectId, onClose }: Props) {
  const { t } = useTranslation();
  const info = usePanorama(projectId);
  const save = useSetPanorama(projectId);
  const run = useRunJob(projectId);
  const activeJob = useEventStore((s) => s.activeJob);
  const [draft, setDraft] = useState<Required<PanoramaSettings> | null>(null);
  const [saving, setSaving] = useState(false);
  const server = normalize(info.data?.settings);
  const value = draft ?? server;
  const identity = JSON.stringify(value);
  const dirty = identity !== JSON.stringify(server);
  // 只改了「贴回地景」时视角几何不变：后端只重新合成，天空堆栈沿用缓存
  const viewChanged =
    JSON.stringify({ ...value, ground: true }) !== JSON.stringify({ ...server, ground: true });
  const ready = info.data?.ready ?? false;
  const busy = activeJob !== null || saving;
  const debounced = useDebounced(identity, PREVIEW_DELAY_MS);
  const requested = useMemo(() => JSON.parse(debounced) as PanoramaSettings, [debounced]);
  const preview = usePanoramaPreview(projectId, requested, ready);
  const change = (update: Partial<PanoramaSettings>) => setDraft({ ...value, ...update });

  const apply = async () => {
    if (busy) return;
    setSaving(true);
    try {
      await save.mutateAsync(value);
      await run.mutateAsync({ target: 'export' });
      setDraft(null);
      onClose();
    } catch (error) {
      notifications.show({ color: 'red', message: errorMessage(t, error) });
    } finally {
      setSaving(false);
    }
  };

  return (
    <Group gap={0} h="100%" align="stretch" wrap="nowrap">
      <div className={classes.viewer}>
        {!ready ? (
          <Center h="100%">
            {info.isLoading ? (
              <Loader size="xs" />
            ) : (
              <Text c="dimmed" size="sm">
                {t('panorama.notReady')}
              </Text>
            )}
          </Center>
        ) : preview.isError ? (
          <Center h="100%">
            <Text c="red" size="sm" role="alert">
              {errorMessage(t, preview.error)}
            </Text>
          </Center>
        ) : preview.data ? (
          <CropCanvas
            image={preview.data.image}
            canvas={preview.data.canvas}
            crop={preview.data.crop}
            camera={preview.data.camera}
            loading={preview.isFetching}
            disabled={busy}
            onCrop={(crop) => change({ frame: 'custom', crop })}
          />
        ) : (
          <Center h="100%">
            <Loader size="sm" />
          </Center>
        )}
      </div>
      <Stack className={classes.panel} p="sm" gap="xs" aria-label={t('panorama.title')}>
        <Group justify="space-between">
          <Text fw={600} size="sm">
            {t('panorama.title')}
          </Text>
          <Badge size="xs" color={dirty ? 'yellow' : 'gray'}>
            {t(dirty ? 'refine.draft' : 'refine.saved')}
          </Badge>
        </Group>
        <ScrollArea style={{ flex: 1, minHeight: 0 }}>
          <Stack gap="sm">
            <Text size="xs" c="dimmed">
              {t('panorama.hint')}
            </Text>
            {info.data && !info.data.supported && (
              <Text size="xs" c="yellow">
                {t('panorama.unsupported')}
              </Text>
            )}
            {info.data?.tracked && (
              <Text size="xs" c="yellow">
                {t('panorama.tracked')}
              </Text>
            )}
            <Select
              label={t('panorama.projection')}
              size="xs"
              allowDeselect={false}
              value={value.projection}
              disabled={busy}
              data={PROJECTIONS.map((p) => ({ value: p, label: t(`panorama.projections.${p}`) }))}
              // 裁切框以投影平面为单位，换投影后不再对应同一范围：回到全部覆盖
              onChange={(v) =>
                v &&
                change({
                  projection: v as PanoramaProjection,
                  ...(value.frame === 'custom' ? { frame: 'auto', crop: null } : {}),
                })
              }
            />
            <TimeSlider info={info.data} value={value.time_s} disabled={busy} onChange={change} />
            <Labeled label={t('panorama.yaw')} value={`${value.yaw_deg.toFixed(0)}°`}>
              <Slider
                min={-180}
                max={180}
                step={1}
                value={value.yaw_deg}
                disabled={busy}
                onChange={(v) => change({ yaw_deg: v })}
                aria-label={t('panorama.yaw')}
              />
            </Labeled>
            <Labeled label={t('panorama.pitch')} value={`${value.pitch_deg.toFixed(0)}°`}>
              <Slider
                min={-90}
                max={90}
                step={1}
                value={value.pitch_deg}
                disabled={busy}
                onChange={(v) => change({ pitch_deg: v })}
                aria-label={t('panorama.pitch')}
              />
            </Labeled>
            <Labeled label={t('panorama.roll')} value={`${value.roll_deg.toFixed(1)}°`}>
              <Slider
                min={-45}
                max={45}
                step={0.5}
                value={value.roll_deg}
                disabled={busy}
                onChange={(v) => change({ roll_deg: v })}
                aria-label={t('panorama.roll')}
              />
            </Labeled>
            <Labeled label={t('panorama.scale')} value={`${value.scale.toFixed(2)}×`}>
              <Slider
                min={0.25}
                max={2}
                step={0.05}
                value={value.scale}
                disabled={busy}
                onChange={(v) => change({ scale: v })}
                aria-label={t('panorama.scale')}
              />
              <Text size="xs" c="dimmed" mt={4}>
                {t('panorama.scaleHint')}
              </Text>
            </Labeled>
            <div>
              <Text size="xs" fw={500} mb={4}>
                {t('panorama.frame')}
              </Text>
              <SegmentedControl
                size="xs"
                fullWidth
                value={value.frame}
                disabled={busy}
                data={(['auto', 'camera', 'custom'] as const).map((f) => ({
                  value: f,
                  label: t(`panorama.frames.${f}`),
                  disabled: f === 'custom' && value.crop === null,
                }))}
                onChange={(f) => change({ frame: f as Required<PanoramaSettings>['frame'] })}
              />
              <Text size="xs" c="dimmed" mt={4}>
                {t('panorama.cropHint')}
              </Text>
            </div>
            <Switch
              label={t('panorama.ground')}
              description={t('panorama.groundHint')}
              checked={value.ground}
              disabled={busy}
              onChange={(e) => change({ ground: e.currentTarget.checked })}
            />
            <Button
              size="compact-xs"
              variant="default"
              disabled={busy}
              onClick={() => change(CAMERA_FRAME)}
            >
              {t('panorama.cameraFrame')}
            </Button>
            {preview.data && (
              <Text size="xs" c={preview.data.scale_limited ? 'yellow' : 'dimmed'}>
                {t('panorama.size', { width: preview.data.width, height: preview.data.height })}
                {preview.data.scale_limited ? ` · ${t('panorama.limited')}` : ''}
              </Text>
            )}
          </Stack>
        </ScrollArea>
        <Text size="xs" c="dimmed">
          {dirty && !viewChanged ? t('panorama.applyGroundHint') : t('panorama.applyHint')}
        </Text>
        <Group grow gap="xs">
          <Button size="xs" variant="default" onClick={onClose} disabled={saving}>
            {t('halpha.close')}
          </Button>
          <Button size="xs" onClick={() => void apply()} disabled={!dirty || busy} loading={saving}>
            {t('panorama.apply')}
          </Button>
        </Group>
      </Stack>
    </Group>
  );
}

function Labeled({
  label,
  value,
  children,
}: {
  label: string;
  value: string;
  children: ReactNode;
}) {
  return (
    <div>
      <Group justify="space-between" mb={2}>
        <Text size="xs" fw={500}>
          {label}
        </Text>
        <Text size="xs" c="dimmed">
          {value}
        </Text>
      </Group>
      {children}
    </div>
  );
}

/** 时间轴：拍摄起止之间任意时刻的星空角度；下方条带为逐帧云量。 */
function TimeSlider({
  info,
  value,
  disabled,
  onChange,
}: {
  info: ReturnType<typeof usePanorama>['data'];
  value: number | null;
  disabled: boolean;
  onChange: (update: Partial<PanoramaSettings>) => void;
}) {
  const { t } = useTranslation();
  const timeline = info?.timeline;
  if (!timeline) return null;
  const { start_s: start, end_s: end, anchor_s: anchor } = timeline;
  const exif = timeline.exif_time;
  const current = value ?? anchor;
  const span = Math.max(end - start, 1);
  const frames = timeline.frames ?? [];
  return (
    <div>
      <Group justify="space-between" mb={2}>
        <Text size="xs" fw={500}>
          {t('panorama.time')}
        </Text>
        <Text size="xs" c="dimmed">
          {clockLabel(current, exif)}
          {value === null ? ` · ${t('panorama.anchor')}` : ''}
        </Text>
      </Group>
      <Slider
        min={start}
        max={end}
        step={Math.max(span / 500, 1)}
        value={current}
        disabled={disabled}
        label={(v) => clockLabel(v, exif)}
        marks={[{ value: anchor, label: '' }]}
        onChange={(v) => onChange({ time_s: v })}
        aria-label={t('panorama.time')}
      />
      <svg className={classes.clouds} viewBox="0 0 100 6" preserveAspectRatio="none" aria-hidden>
        {frames.map((f) => (
          <rect
            key={f.time_s}
            x={((f.time_s - start) / span) * 100}
            y={6 - 6 * Math.min(1, f.cloud_fraction * 3)}
            width={Math.max(100 / Math.max(frames.length, 1), 0.3)}
            height={6 * Math.min(1, f.cloud_fraction * 3)}
          />
        ))}
      </svg>
      <Group justify="space-between">
        <Text size="xs" c="dimmed">
          {clockLabel(start, exif)}
        </Text>
        <Button
          size="compact-xs"
          variant="subtle"
          disabled={disabled || value === null}
          onClick={() => onChange({ time_s: null })}
        >
          {t('panorama.resetTime')}
        </Button>
        <Text size="xs" c="dimmed">
          {clockLabel(end, exif)}
        </Text>
      </Group>
      <Text size="xs" c="dimmed">
        {t('panorama.rotation', { rate: timeline.rotation_deg_per_hour.toFixed(1) })}
      </Text>
    </div>
  );
}

/** 整个画布的预览；显示当前输出范围与相机画幅，拖拽画出新的裁切框。 */
function CropCanvas({
  image,
  canvas,
  crop,
  camera,
  loading,
  disabled,
  onCrop,
}: {
  image: string;
  canvas: Bounds;
  crop: Bounds;
  camera: Bounds | null;
  loading: boolean;
  disabled: boolean;
  onCrop: (crop: Bounds) => void;
}) {
  const { t } = useTranslation();
  const box = useRef<HTMLDivElement>(null);
  const { ref: areaRef, width: areaWidth, height: areaHeight } = useElementSize();
  const [drag, setDrag] = useState<{ x0: number; y0: number; x1: number; y1: number } | null>(null);
  const [cw, ch] = [canvas[2] - canvas[0], canvas[3] - canvas[1]];
  const toPct = (b: Bounds) => ({
    left: `${((b[0] - canvas[0]) / cw) * 100}%`,
    top: `${((b[1] - canvas[1]) / ch) * 100}%`,
    width: `${((b[2] - b[0]) / cw) * 100}%`,
    height: `${((b[3] - b[1]) / ch) * 100}%`,
  });
  const fraction = (e: PointerEvent<HTMLDivElement>) => {
    const rect = box.current?.getBoundingClientRect();
    if (!rect) return { x: 0, y: 0 };
    return {
      x: Math.min(1, Math.max(0, (e.clientX - rect.left) / rect.width)),
      y: Math.min(1, Math.max(0, (e.clientY - rect.top) / rect.height)),
    };
  };
  const finish = () => {
    if (!drag) return;
    const [x0, x1] = [Math.min(drag.x0, drag.x1), Math.max(drag.x0, drag.x1)];
    const [y0, y1] = [Math.min(drag.y0, drag.y1), Math.max(drag.y0, drag.y1)];
    setDrag(null);
    if (x1 - x0 < 0.02 || y1 - y0 < 0.02) return;
    onCrop([canvas[0] + x0 * cw, canvas[1] + y0 * ch, canvas[0] + x1 * cw, canvas[1] + y1 * ch]);
  };
  const dragBounds: Bounds | null = drag
    ? [
        canvas[0] + Math.min(drag.x0, drag.x1) * cw,
        canvas[1] + Math.min(drag.y0, drag.y1) * ch,
        canvas[0] + Math.max(drag.x0, drag.x1) * cw,
        canvas[1] + Math.max(drag.y0, drag.y1) * ch,
      ]
    : null;
  // 按容器大小等比适配（只靠 CSS 的 aspect-ratio 在矮而宽的容器中会被拉伸）
  const ratio = cw / ch;
  const fitWidth = Math.max(1, Math.min(areaWidth, areaHeight * ratio));
  return (
    <div ref={areaRef} className={classes.area}>
      <div
        ref={box}
        className={classes.canvas}
        style={{ width: fitWidth, height: fitWidth / ratio }}
        data-loading={loading || undefined}
        onPointerDown={(e) => {
          if (disabled) return;
          e.currentTarget.setPointerCapture(e.pointerId);
          const p = fraction(e);
          setDrag({ x0: p.x, y0: p.y, x1: p.x, y1: p.y });
        }}
        onPointerMove={(e) => {
          if (!drag) return;
          const p = fraction(e);
          setDrag({ ...drag, x1: p.x, y1: p.y });
        }}
        onPointerUp={finish}
        onPointerCancel={() => setDrag(null)}
      >
        <img src={image} alt={t('panorama.preview')} className={classes.image} draggable={false} />
        {camera && <div className={classes.camera} style={toPct(camera)} />}
        <div className={classes.crop} style={toPct(dragBounds ?? crop)} />
      </div>
    </div>
  );
}
