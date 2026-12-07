import { Button, Center, Loader, Modal, Stack, Text } from '@mantine/core';
import { useState } from 'react';
import { useTranslation } from 'react-i18next';

import {
  useCancelJob,
  useCreateHalphaPreview,
  useHalphaPreviewInfo,
  usePreviewJob,
} from '@/api/queries';
import { withToken } from '@/api/token';
import type { HalphaPreviewRequest, ResultPreviewJob } from '@/api/types';
import { DeepZoomImage } from '@/features/viewer/DeepZoomImage';
import { errorMessage } from '@/i18n';
import { CompareLayer } from './CompareLayer';

interface Props {
  projectId: string;
  request: HalphaPreviewRequest;
  disabled: boolean;
}

export function HalphaPreview({ projectId, request, disabled }: Props) {
  const { t } = useTranslation();
  const create = useCreateHalphaPreview(projectId);
  const cancel = useCancelJob(projectId);
  const [opened, setOpened] = useState(false);
  const [submission, setSubmission] = useState<ResultPreviewJob | null>(null);
  const job = usePreviewJob(projectId, submission?.job.id ?? null);
  const current = job.data ?? submission?.job;
  const info = useHalphaPreviewInfo(
    projectId,
    current?.status === 'done' ? (submission?.cache_key ?? null) : null,
  );
  const close = () => {
    if (create.isPending) return;
    if (current && !current.finished_at) cancel.mutate(current.id);
    setOpened(false);
    setSubmission(null);
  };
  return (
    <>
      <Button
        size="xs"
        variant="light"
        disabled={disabled}
        onClick={() => {
          setOpened(true);
          setSubmission(null);
          create.mutate(request, { onSuccess: setSubmission });
        }}
      >
        {t('halpha.preview')}
      </Button>
      <Modal
        opened={opened}
        onClose={close}
        title={t('halpha.preview')}
        size={1100}
        closeOnClickOutside={false}
        withCloseButton={!create.isPending}
        closeOnEscape={!create.isPending}
      >
        <Stack gap="sm">
          <Text size="xs" c="dimmed">
            {t('halpha.previewHint')}
          </Text>
          {create.isError ? (
            <Text c="red" role="alert">
              {errorMessage(t, create.error)}
            </Text>
          ) : current?.status === 'failed' ||
            current?.status === 'cancelled' ||
            job.isError ||
            info.isError ? (
            <Text c="red" role="alert">
              {current?.error ?? t('refine.preview.failed')}
            </Text>
          ) : info.data && current?.status === 'done' ? (
            <div style={{ height: 'min(65vh,650px)', minHeight: 260 }}>
              <DeepZoomImage
                url={withToken(info.data.result_url)}
                fullWidth={1}
                label={t('halpha.preview')}
              >
                <CompareLayer
                  beforeUrl={withToken(info.data.before_url)}
                  beforeLabel={t('halpha.before')}
                  afterLabel={t('halpha.after')}
                  ariaLabel={t('halpha.compare')}
                />
              </DeepZoomImage>
            </div>
          ) : (
            <Center h={280}>
              <Stack align="center">
                <Loader size="sm" />
                <Text size="sm">{t('halpha.running')}</Text>
              </Stack>
            </Center>
          )}
          <Button size="xs" variant="default" disabled={create.isPending} onClick={close}>
            {t(current && !current.finished_at ? 'refine.preview.cancel' : 'halpha.back')}
          </Button>
        </Stack>
      </Modal>
    </>
  );
}
