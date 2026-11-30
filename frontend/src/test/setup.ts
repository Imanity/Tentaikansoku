import '@testing-library/jest-dom/vitest';
import '@/i18n';

// Mantine 依赖的浏览器 API 在 jsdom 中缺失，这里补齐最小实现
Object.defineProperty(window, 'matchMedia', {
  writable: true,
  value: (query: string) => ({
    matches: false,
    media: query,
    onchange: null,
    addListener: () => {},
    removeListener: () => {},
    addEventListener: () => {},
    removeEventListener: () => {},
    dispatchEvent: () => false,
  }),
});

class ResizeObserverStub {
  observe() {}
  unobserve() {}
  disconnect() {}
}
window.ResizeObserver = ResizeObserverStub;

// jsdom 没有实现滚动
Element.prototype.scrollIntoView = () => {};
