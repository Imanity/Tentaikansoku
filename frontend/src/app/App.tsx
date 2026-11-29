import { Alert, Center, Container, MantineProvider } from '@mantine/core';
import { Notifications } from '@mantine/notifications';
import { IconLock } from '@tabler/icons-react';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { useTranslation } from 'react-i18next';
import { createBrowserRouter, Navigate, RouterProvider } from 'react-router';

import { ProjectPage } from '@/features/project/ProjectPage';
import { StartPage } from '@/features/project/StartPage';

import { theme } from './theme';

const queryClient = new QueryClient({
  defaultOptions: { queries: { refetchOnWindowFocus: false } },
});

const router = createBrowserRouter([
  { path: '/', element: <StartPage /> },
  { path: '/project/:projectId', element: <ProjectPage /> },
  { path: '*', element: <Navigate to="/" replace /> },
]);

function TokenMissing() {
  const { t } = useTranslation();
  return (
    <Center h="100vh">
      <Container size="sm">
        <Alert icon={<IconLock />} title={t('token.missingTitle')} color="yellow">
          {t('token.missingBody')}
        </Alert>
      </Container>
    </Center>
  );
}

export function App({ hasToken }: { hasToken: boolean }) {
  return (
    <MantineProvider theme={theme} defaultColorScheme="dark">
      <Notifications position="top-right" />
      <QueryClientProvider client={queryClient}>
        {hasToken ? <RouterProvider router={router} /> : <TokenMissing />}
      </QueryClientProvider>
    </MantineProvider>
  );
}
