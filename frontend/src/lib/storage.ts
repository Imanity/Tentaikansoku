// localStorage 只用于个人便利项（如上次浏览的目录）；任何读写都可能失败，必须容错。
export function readLocal(key: string): string | null {
  try {
    return window.localStorage.getItem(key);
  } catch {
    return null;
  }
}

export function writeLocal(key: string, value: string): void {
  try {
    window.localStorage.setItem(key, value);
  } catch {
    // 存储不可用时忽略
  }
}
