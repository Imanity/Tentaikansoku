import i18n, { type TFunction } from 'i18next';
import { initReactI18next } from 'react-i18next';

import { ApiError } from '@/api/client';

import en from './locales/en';
import zhCN from './locales/zh-CN';

void i18n.use(initReactI18next).init({
  resources: {
    'zh-CN': { translation: zhCN },
    en: { translation: en },
  },
  lng: 'zh-CN',
  fallbackLng: 'zh-CN',
  interpolation: { escapeValue: false },
});

/** 把任意错误转换为面向用户的文案：后端错误按 message_key 翻译。 */
export function errorMessage(t: TFunction, error: unknown): string {
  if (error instanceof ApiError && error.body) {
    return t(error.body.message_key, { ...error.body.params, defaultValue: error.body.detail });
  }
  if (error instanceof TypeError) return t('errors.network');
  return error instanceof Error ? error.message : String(error);
}

export default i18n;
