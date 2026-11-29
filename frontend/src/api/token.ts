// 会话令牌：启动器以 ?token= 传入，随后存入 sessionStorage 并从地址栏移除。
// 详见 docs/architecture/overview.md §10。
const STORAGE_KEY = 'tks.token';

let token: string | null = null;

function readStorage(): string | null {
  try {
    return window.sessionStorage.getItem(STORAGE_KEY);
  } catch {
    return null;
  }
}

function writeStorage(value: string): void {
  try {
    window.sessionStorage.setItem(STORAGE_KEY, value);
  } catch {
    // 隐私模式等情况下存储不可用：仅保存在内存中
  }
}

/** 应用启动时调用一次。返回可用的令牌（可能为空）。 */
export function initToken(): string | null {
  const url = new URL(window.location.href);
  const fromUrl = url.searchParams.get('token');
  if (fromUrl) {
    writeStorage(fromUrl);
    url.searchParams.delete('token');
    window.history.replaceState(window.history.state, '', url.toString());
    token = fromUrl;
  } else {
    token = readStorage();
  }
  return token;
}

export function getToken(): string {
  return token ?? '';
}

/** 为无法设置请求头的场景（<img>、下载链接、WebSocket）附加令牌查询参数。 */
export function withToken(url: string): string {
  const sep = url.includes('?') ? '&' : '?';
  return `${url}${sep}token=${encodeURIComponent(getToken())}`;
}
