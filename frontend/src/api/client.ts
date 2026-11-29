import createClient, { type Middleware } from 'openapi-fetch';

import type { paths } from './generated/schema';
import { getToken } from './token';
import type { ErrorBody } from './types';

const auth: Middleware = {
  onRequest({ request }) {
    request.headers.set('X-TKS-Token', getToken());
    return request;
  },
};

export const api = createClient<paths>({ baseUrl: '' });
api.use(auth);

/** 后端统一错误格式 {"error": {...}} 对应的异常。 */
export class ApiError extends Error {
  readonly status: number;
  readonly body: ErrorBody | null;

  constructor(status: number, body: ErrorBody | null) {
    super(body?.detail ?? `HTTP ${status}`);
    this.name = 'ApiError';
    this.status = status;
    this.body = body;
  }
}

function errorBodyOf(error: unknown): ErrorBody | null {
  if (typeof error === 'object' && error !== null && 'error' in error) {
    const body = (error as { error: unknown }).error;
    if (typeof body === 'object' && body !== null && 'message_key' in body) {
      return body as ErrorBody;
    }
  }
  return null;
}

interface FetchResult<T> {
  data?: T;
  error?: unknown;
  response: Response;
}

/** 解包 openapi-fetch 的结果：成功返回数据，失败抛出 ApiError。 */
export async function unwrap<T>(promise: Promise<FetchResult<T>>): Promise<T> {
  const { data, error, response } = await promise;
  if (!response.ok || data === undefined) {
    throw new ApiError(response.status, errorBodyOf(error));
  }
  return data;
}
