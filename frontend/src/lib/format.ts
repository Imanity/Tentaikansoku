/** 时长：<1s 显示毫秒，<60s 显示一位小数秒，否则 m:ss。 */
export function formatDuration(seconds: number): string {
  if (seconds < 1) return `${Math.round(seconds * 1000)} ms`;
  if (seconds < 60) return `${seconds.toFixed(1)} s`;
  return formatClock(seconds);
}

/** m:ss（超过一小时为 h:mm:ss）。 */
export function formatClock(seconds: number): string {
  const total = Math.max(0, Math.round(seconds));
  const h = Math.floor(total / 3600);
  const m = Math.floor((total % 3600) / 60);
  const s = String(total % 60).padStart(2, '0');
  return h > 0 ? `${h}:${String(m).padStart(2, '0')}:${s}` : `${m}:${s}`;
}

/** 本地时间 HH:MM:SS。 */
export function formatTime(iso: string): string {
  const d = new Date(iso);
  return Number.isNaN(d.getTime()) ? iso : d.toLocaleTimeString('zh-CN', { hour12: false });
}

/** 本地日期时间（简短）。 */
export function formatDateTime(iso: string): string {
  const d = new Date(iso);
  return Number.isNaN(d.getTime())
    ? iso
    : d.toLocaleString('zh-CN', { hour12: false, dateStyle: 'short', timeStyle: 'short' });
}

/** 指标数值：保留 4 位有效数字。 */
export function formatNumber(value: number): string {
  if (!Number.isFinite(value)) return String(value);
  if (value !== 0 && Math.abs(value) < 1e-3) return value.toExponential(3);
  return Number(value.toPrecision(4)).toString();
}

/** 文件大小：KB / MB / GB（1024 进制）。 */
export function formatBytes(bytes: number): string {
  const units = ['B', 'KB', 'MB', 'GB', 'TB'];
  let value = bytes;
  let unit = 0;
  while (value >= 1024 && unit < units.length - 1) {
    value /= 1024;
    unit += 1;
  }
  return `${unit === 0 ? value : value.toFixed(1)} ${units[unit]}`;
}

/** 曝光时间：≥ 1 秒显示「15s」，否则「1/250」。 */
export function formatExposure(seconds: number): string {
  if (seconds >= 1) return `${Number(seconds.toPrecision(3))}s`;
  return `1/${Math.round(1 / seconds)}`;
}

/** EXIF 本地时间（ISO，无时区）原样显示为「YYYY-MM-DD HH:MM:SS」。 */
export function formatCaptureTime(local: string): string {
  return local.replace('T', ' ').replace(/\.\d+$/, '');
}
