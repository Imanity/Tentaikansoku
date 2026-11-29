import { formatClock, formatDuration, formatNumber } from './format';

describe('format', () => {
  it('formats durations', () => {
    expect(formatDuration(0.25)).toBe('250 ms');
    expect(formatDuration(3.21)).toBe('3.2 s');
    expect(formatDuration(75)).toBe('1:15');
  });

  it('formats clocks', () => {
    expect(formatClock(5)).toBe('0:05');
    expect(formatClock(3725)).toBe('1:02:05');
  });

  it('formats metric numbers', () => {
    expect(formatNumber(3.14159)).toBe('3.142');
    expect(formatNumber(0.000123)).toBe('1.230e-4');
    expect(formatNumber(0)).toBe('0');
  });
});
