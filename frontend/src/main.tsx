import '@mantine/core/styles.css';
import '@mantine/notifications/styles.css';
import './i18n';

import { StrictMode } from 'react';
import { createRoot } from 'react-dom/client';

import { initToken } from './api/token';
import { App } from './app/App';

const hasToken = Boolean(initToken());
const root = document.getElementById('root');
if (!root) throw new Error('缺少 #root 元素');

createRoot(root).render(
  <StrictMode>
    <App hasToken={hasToken} />
  </StrictMode>,
);
