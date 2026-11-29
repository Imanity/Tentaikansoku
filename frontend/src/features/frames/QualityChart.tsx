import { Center, SegmentedControl, Stack, Text, useComputedColorScheme } from '@mantine/core';
import { LineChart } from 'echarts/charts';
import { GridComponent, MarkLineComponent, TooltipComponent } from 'echarts/components';
import * as echarts from 'echarts/core';
import { CanvasRenderer } from 'echarts/renderers';
import { useEffect, useEffectEvent, useRef, useState } from 'react';
import { useTranslation } from 'react-i18next';

import type { FrameEntry, FrameList } from '@/api/types';
import { formatNumber } from '@/lib/format';
import { readLocal, writeLocal } from '@/lib/storage';

import { effectiveReference, flagLabels } from './frameModel';

echarts.use([LineChart, GridComponent, TooltipComponent, MarkLineComponent, CanvasRenderer]);

const METRICS = [
  'star_count',
  'fwhm',
  'eccentricity',
  'background',
  'score',
  'align_rms',
  'align_matched',
] as const;
type Metric = (typeof METRICS)[number];
const METRIC_KEY = 'tks.quality.metric';

interface QualityChartProps {
  list: FrameList;
  selected: string | null;
  onSelect: (frameId: string) => void;
}

function metricValue(frame: FrameEntry, metric: Metric): number | null {
  if (metric === 'align_rms') return frame.alignment?.rms_px ?? null;
  if (metric === 'align_matched') return frame.alignment ? frame.alignment.matched : null;
  const q = frame.quality;
  if (!q) return null;
  return q[metric] ?? null;
}

/** 中央「质量曲线」视图：逐帧指标折线，可疑帧橙色、剔除帧灰色、基准帧星形；点击定位帧。 */
export default function QualityChart({ list, selected, onSelect }: QualityChartProps) {
  const { t } = useTranslation();
  const scheme = useComputedColorScheme('dark');
  const ref = useRef<HTMLDivElement>(null);
  const chartRef = useRef<echarts.ECharts | null>(null);
  const [metric, setMetric] = useState<Metric>(() => {
    const saved = readLocal(METRIC_KEY);
    return (METRICS as readonly string[]).includes(saved ?? '') ? (saved as Metric) : 'star_count';
  });

  const frames = list.frames;
  const analyzed = frames.some((f) => f.quality);
  const onPointClick = useEffectEvent((index: number) => {
    const id = frames[index]?.id;
    if (id) onSelect(id);
  });

  useEffect(() => {
    const element = ref.current;
    if (!element || !analyzed) return;
    const chart = echarts.init(element, undefined, { renderer: 'canvas' });
    chartRef.current = chart;
    chart.on('click', (params) => onPointClick(params.dataIndex));
    const observer = new ResizeObserver(() => chart.resize());
    observer.observe(element);
    return () => {
      observer.disconnect();
      chart.dispose();
      chartRef.current = null;
    };
    // 数据变化由下方 setOption 更新；这里只在挂载 / 分析状态变化时重建图表
  }, [analyzed]);

  useEffect(() => {
    const chart = chartRef.current;
    if (!chart) return;
    const dark = scheme === 'dark';
    const text = dark ? '#a6a7ab' : '#495057';
    const grid = dark ? '#2c2e33' : '#e9ecef';
    const reference = effectiveReference(list);
    const selectedIndex = frames.findIndex((f) => f.id === selected);
    chart.setOption(
      {
        animation: false,
        grid: { left: 56, right: 24, top: 24, bottom: 40 },
        tooltip: {
          trigger: 'item',
          formatter: (p: { dataIndex: number }) => {
            const f = frames[p.dataIndex];
            if (!f) return '';
            const value = metricValue(f, metric);
            const flags = f.quality?.flags.length ? `<br/>${flagLabels(t, f.quality.flags)}` : '';
            const state = f.excluded ? `<br/>${t('frames.excluded')}` : '';
            return `${f.index + 1}. ${f.name}<br/>${t(`quality.metrics.${metric}`)}：${
              value == null ? '—' : formatNumber(value)
            }${flags}${state}`;
          },
        },
        xAxis: {
          type: 'category',
          name: t('quality.frameIndex'),
          nameLocation: 'middle',
          nameGap: 26,
          data: frames.map((f) => f.index + 1),
          axisLabel: { color: text },
          axisLine: { lineStyle: { color: grid } },
        },
        yAxis: {
          type: 'value',
          scale: true,
          axisLabel: { color: text, formatter: (v: number) => formatNumber(v) },
          splitLine: { lineStyle: { color: grid } },
        },
        series: [
          {
            type: 'line',
            data: frames.map((f) => ({
              value: metricValue(f, metric),
              symbol: reference?.id === f.id ? 'pin' : 'circle',
              symbolSize: reference?.id === f.id ? 22 : f.id === selected ? 10 : 6,
              itemStyle: {
                color: f.excluded
                  ? '#868e96'
                  : f.alignment?.status === 'failed'
                    ? '#fa5252'
                    : reference?.id === f.id
                      ? '#fcc419'
                      : f.quality?.flags.length
                        ? '#ff922b'
                        : '#4dabf7',
              },
            })),
            lineStyle: { color: '#4dabf7', width: 1.5 },
            connectNulls: true,
            markLine:
              selectedIndex >= 0
                ? {
                    symbol: 'none',
                    silent: true,
                    label: { show: false },
                    lineStyle: { color: text, type: 'dashed' },
                    data: [{ xAxis: selectedIndex }],
                  }
                : undefined,
          },
        ],
      },
      { notMerge: true },
    );
  }, [frames, list, metric, selected, scheme, t]);

  if (!analyzed) {
    return (
      <Center h="100%">
        <Text c="dimmed" size="sm">
          {t('quality.notAnalyzed')}
        </Text>
      </Center>
    );
  }

  return (
    <Stack h="100%" gap="xs" p="xs">
      <SegmentedControl
        size="xs"
        style={{ alignSelf: 'center' }}
        value={metric}
        onChange={(value) => {
          setMetric(value as Metric);
          writeLocal(METRIC_KEY, value);
        }}
        data={METRICS.map((m) => ({ value: m, label: t(`quality.metrics.${m}`) }))}
      />
      <div ref={ref} style={{ flex: 1, minHeight: 0 }} />
    </Stack>
  );
}
