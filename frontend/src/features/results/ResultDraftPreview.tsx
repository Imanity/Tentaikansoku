import { Button, Center, Group, Loader, Modal, SegmentedControl, Stack, Text } from '@mantine/core';
import { useRef, useState } from 'react';
import { useTranslation } from 'react-i18next';

import {
  useCancelJob,
  useCreateResultPreview,
  usePreviewJob,
  useResultPreviewInfo,
} from '@/api/queries';
import { withToken } from '@/api/token';
import type { ResultPreviewJob, ResultPreviewRequest } from '@/api/types';
import { DeepZoomImage, type ViewerApi } from '@/features/viewer/DeepZoomImage';
import { errorMessage } from '@/i18n';

import { CompareLayer } from './CompareLayer';

interface Props {
  projectId: string;
  request: ResultPreviewRequest;
  disabled: boolean;
}

/** 预览使用快照任务；退出不保存草稿，关闭运行中的预览只取消它自己的任务。 */
export function ResultDraftPreview({ projectId, request, disabled }: Props) {
  const { t } = useTranslation();
  const create = useCreateResultPreview(projectId);
  const cancel = useCancelJob(projectId);
  const [opened, setOpened] = useState(false);
  const [focus, setFocus] = useState('meteor');
  const [submission, setSubmission] = useState<ResultPreviewJob | null>(null);
  const job = usePreviewJob(projectId, submission?.job.id ?? null);
  const info = useResultPreviewInfo(
    projectId,
    job.data?.status === 'done' ? (submission?.cache_key ?? null) : null,
  );
  const apiRef = useRef<ViewerApi | null>(null);
  const currentJob = job.data ?? submission?.job;
  const failed = currentJob?.status === 'failed' || currentJob?.status === 'cancelled';
  const close = () => {
    if (create.isPending) return;
    if (currentJob && !currentJob.finished_at) cancel.mutate(currentJob.id);
    setOpened(false);
    setSubmission(null);
  };
  return (
    <>
      {request.candidate && (
        <SegmentedControl
          size="xs"
          value={focus}
          onChange={setFocus}
          disabled={disabled}
          data={[
            { value: 'meteor', label: t('refine.preview.meteor') },
            { value: 'sky', label: t('refine.preview.sky') },
          ]}
        />
      )}
      <Button
        size="xs"
        variant="light"
        disabled={disabled}
        onClick={() => {
          setOpened(true);
          setSubmission(null);
          create.mutate(
            { ...request, candidate: focus === 'sky' ? null : request.candidate },
            { onSuccess: setSubmission },
          );
        }}
      >
        {t('refine.preview.title')}
      </Button>
      <Modal
        opened={opened}
        onClose={close}
        title={t('refine.preview.title')}
        size="min(1000px, 95vw)"
        withCloseButton={!create.isPending}
        closeOnEscape={!create.isPending}
        closeOnClickOutside={false}
      >
        <Stack gap="sm">
          <Text size="xs" c="dimmed">
            {t('refine.preview.hint')}
          </Text>
          {create.isError ? (
            <Text c="red" role="alert">
              {errorMessage(t, create.error)}
            </Text>
          ) : failed || job.isError || info.isError ? (
            <Text c="red" role="alert">
              {t('refine.preview.failed')}
            </Text>
          ) : info.data && currentJob?.status === 'done' ? (
            <>
              <Group justify="space-between">
                <Text size="xs">
                  {t('refine.preview.region', {
                    x: info.data.x,
                    y: info.data.y,
                    width: info.data.width,
                    height: info.data.height,
                  })}
                </Text>
                <Group gap="xs">
                  <Button
                    variant="default"
                    size="compact-xs"
                    onClick={() => apiRef.current?.home()}
                  >
                    {t('frame.fit')}
                  </Button>
                  <Button
                    variant="default"
                    size="compact-xs"
                    onClick={() => apiRef.current?.oneToOne()}
                  >
                    {t('refine.preview.actual')}
                  </Button>
                </Group>
              </Group>
              <div style={{ height: 'min(55vh, 550px)', minHeight: 260 }}>
                <DeepZoomImage
                  url={withToken(info.data.result_url)}
                  fullWidth={info.data.width}
                  apiRef={apiRef}
                  label={t('refine.preview.image')}
                >
                  <CompareLayer
                    beforeUrl={withToken(info.data.before_url)}
                    beforeLabel={t('refine.preview.before')}
                    afterLabel={t('refine.preview.after')}
                    ariaLabel={t('refine.preview.compare')}
                  />
                </DeepZoomImage>
              </div>
            </>
          ) : (
            <Center h={260}>
              <Stack align="center">
                <Loader size="sm" />
                <Text size="sm">{t('refine.preview.running')}</Text>
              </Stack>
            </Center>
          )}
          <Button size="xs" variant="default" disabled={create.isPending} onClick={close}>
            {t(
              currentJob && !currentJob.finished_at
                ? 'refine.preview.cancel'
                : 'refine.preview.close',
            )}
          </Button>
        </Stack>
      </Modal>
    </>
  );
}
