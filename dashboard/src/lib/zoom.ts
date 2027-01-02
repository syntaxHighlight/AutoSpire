export interface ZoomRange {
  start: number;
  end: number;
}

export interface SafariGestureEvent extends UIEvent {
  readonly scale: number;
  readonly rotation: number;
  readonly clientX: number;
  readonly clientY: number;
}

declare global {
  interface HTMLElementEventMap {
    gesturestart: SafariGestureEvent;
    gesturechange: SafariGestureEvent;
    gestureend: SafariGestureEvent;
  }
}

export interface PinchZoomDelta {
  ratio: number;
  clientX: number | null;
  clientY: number | null;
}

export function attachPinchZoomListeners(
  element: HTMLElement,
  onPinch: (delta: PinchZoomDelta) => void,
): () => void {
  let lastGestureScale = 1;
  const onGestureStart = (e: SafariGestureEvent) => {
    e.preventDefault();
    lastGestureScale = Number(e.scale) || 1;
  };
  const onGestureChange = (e: SafariGestureEvent) => {
    e.preventDefault();
    const scaleNow = Number(e.scale) || 1;
    const ratio = scaleNow / (lastGestureScale || 1);
    lastGestureScale = scaleNow;
    if (!Number.isFinite(ratio) || ratio <= 0 || Math.abs(ratio - 1) < 1e-4) return;
    const clientX = typeof e.clientX === "number" && Number.isFinite(e.clientX) ? e.clientX : null;
    const clientY = typeof e.clientY === "number" && Number.isFinite(e.clientY) ? e.clientY : null;
    onPinch({ ratio, clientX, clientY });
  };
  const onGestureEnd = (e: SafariGestureEvent) => {
    e.preventDefault();
    lastGestureScale = 1;
  };

  element.addEventListener("gesturestart", onGestureStart, { passive: false });
  element.addEventListener("gesturechange", onGestureChange, { passive: false });
  element.addEventListener("gestureend", onGestureEnd, { passive: false });

  return () => {
    element.removeEventListener("gesturestart", onGestureStart);
    element.removeEventListener("gesturechange", onGestureChange);
    element.removeEventListener("gestureend", onGestureEnd);
  };
}

export interface WheelEventLike {
  ctrlKey?: boolean;
  metaKey?: boolean;
  altKey?: boolean;
  shiftKey?: boolean;
  deltaX?: number;
  deltaY?: number;
  deltaMode?: number;
}

export interface WheelZoomIntent {
  zoomX: boolean;
  zoomY: boolean;
}

export function computeZoomWindow(
  cur: ZoomRange | null | undefined,
  factor: number,
  anchorFrac = 0.5,
  minSpan = 1,
): ZoomRange | null {
  const start = cur ? cur.start : 0;
  const end = cur ? cur.end : 100;
  const span = Math.max(minSpan, end - start);
  const nextSpan = Math.max(minSpan, Math.min(100, span * factor));
  const anchor = Math.max(0, Math.min(1, anchorFrac));
  const center = start + span * anchor;
  let nextStart = center - nextSpan * anchor;
  let nextEnd = nextStart + nextSpan;
  if (nextStart < 0) { nextEnd -= nextStart; nextStart = 0; }
  if (nextEnd > 100) { nextStart -= nextEnd - 100; nextEnd = 100; }
  nextStart = Math.max(0, nextStart);
  nextEnd = Math.min(100, nextEnd);
  if (factor >= 1 && nextStart <= 0.25 && nextEnd >= 99.75) return null;
  if (nextEnd - nextStart >= 99.999) return null;
  return { start: nextStart, end: nextEnd };
}

export function computePanWindow(cur: ZoomRange | null | undefined, deltaFrac: number): ZoomRange | null {
  if (!cur) return null;
  const span = cur.end - cur.start;
  if (span >= 99.5) return null;
  const shift = deltaFrac * span;
  let nextStart = cur.start + shift;
  let nextEnd = cur.end + shift;
  if (nextStart < 0) { nextStart = 0; nextEnd = span; }
  if (nextEnd > 100) { nextEnd = 100; nextStart = 100 - span; }
  return { start: nextStart, end: nextEnd };
}

export function normalizeWheelPixels(delta: number | undefined, deltaMode: number | undefined): number {
  const val = Number(delta) || 0;
  if (deltaMode === 1) return val * 16;
  if (deltaMode === 2) return val * 400;
  return val;
}

export function resolveWheelZoomIntent(e: WheelEventLike | null | undefined): WheelZoomIntent | null {
  const primary = Boolean(e?.ctrlKey || e?.metaKey);
  const altOnly = Boolean(!primary && e?.altKey);
  if (!primary && !altOnly) return null;
  return {
    zoomX: !e?.shiftKey,
    zoomY: !(primary && e?.altKey),
  };
}

export function resolveWheelZoomDelta(e: WheelEventLike | null | undefined): number {
  const dy = normalizeWheelPixels(e?.deltaY, e?.deltaMode);
  const dx = normalizeWheelPixels(e?.deltaX, e?.deltaMode);
  if (e?.shiftKey && Math.abs(dy) < 0.5 && Math.abs(dx) > 0) return dx;
  if (Math.abs(dy) >= 0.05) return dy;
  return 0;
}

export function computeWheelZoomFactor(zoomDelta: number): number {
  const clamped = Math.max(-36, Math.min(36, Number(zoomDelta) || 0));
  return Math.exp(clamped * 0.014);
}

export function resolveWheelPanDelta(e: WheelEventLike | null | undefined): { dx: number; dy: number } {
  let dx = normalizeWheelPixels(e?.deltaX, e?.deltaMode);
  let dy = normalizeWheelPixels(e?.deltaY, e?.deltaMode);
  if (Math.abs(dx) < 0.5 && e?.shiftKey && Math.abs(dy) >= 0.5) {
    dx = dy;
    dy = 0;
  }
  return { dx, dy };
}

export function resolveChartWheelPan(
  e: WheelEventLike | null | undefined,
  { hasXZoom = false, hasYZoom = false } = {},
): { dx: number; dy: number } {
  const { dx, dy } = resolveWheelPanDelta(e);
  const ax = Math.abs(dx);
  const ay = Math.abs(dy);
  if (e?.shiftKey) {
    return { dx: hasXZoom && ax > 0.5 ? dx : 0, dy: 0 };
  }
  let outX = 0;
  let outY = 0;
  if (hasXZoom && hasYZoom) {
    if (ax > 0.5 && !(ay > ax * 2.5 && ax < 4)) outX = dx;
    if (ay > 0.5 && !(ax > ay * 2.5 && ay < 4)) outY = dy;
  } else if (hasXZoom) {
    if (ax > 0.5 && ax >= ay * 1.25) outX = dx;
  } else if (hasYZoom) {
    if (ay > 0.5 && ay >= ax * 1.25) outY = dy;
  }
  return { dx: outX, dy: outY };
}
