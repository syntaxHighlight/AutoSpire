import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { act, cleanup, fireEvent, render, screen } from "@testing-library/react";
import { createRef } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { type ChartsGridHandle, ChartsGrid } from "../../src/components/ChartsGrid";
import { clearColorCache } from "../../src/lib/colors";
import type { RunSummary, SeriesPayload } from "../../src/types/api";
import { type DashboardConfig, normalizeDashboardConfig } from "../../src/types/config";

interface FakeChartInstance {
  group: string;
  el: HTMLElement;
  setOption: ReturnType<typeof vi.fn>;
  resize: ReturnType<typeof vi.fn>;
  dispose: ReturnType<typeof vi.fn>;
  on: ReturnType<typeof vi.fn>;
  dispatchAction: ReturnType<typeof vi.fn>;
  getOption: ReturnType<typeof vi.fn>;
  getDataURL: ReturnType<typeof vi.fn>;
}

const mockCharts: FakeChartInstance[] = [];
const mockConnect = vi.fn();
const mockInit = vi.fn((el: HTMLElement) => {
  const inst: FakeChartInstance = {
    group: "",
    el,
    setOption: vi.fn(),
    resize: vi.fn(),
    dispose: vi.fn(),
    on: vi.fn(),
    dispatchAction: vi.fn(),
    getOption: vi.fn(() => ({ dataZoom: [] })),
    getDataURL: vi.fn(() => "data:image/png;base64,AAAA"),
  };
  mockCharts.push(inst);
  return inst;
});

vi.mock("../../src/lib/echarts", async (importOriginal) => {
  const actual = await importOriginal<typeof import("../../src/lib/echarts")>();
  return {
    ...actual,
    echarts: {
      ...actual.echarts,
      init: (el: HTMLElement) => mockInit(el),
      connect: (group: string) => mockConnect(group),
    },
  };
});

const REPO_ROOT = resolve(import.meta.dirname, "../../..");
const CFG = normalizeDashboardConfig(
  JSON.parse(readFileSync(resolve(REPO_ROOT, "configs/dashboard.json"), "utf-8")) as DashboardConfig,
);

const RUNS: RunSummary[] = [
  { id: "r1", name: "r1", experiment: "exp-v8", latest_round: 3, active: true },
];

const SERIES_BY_RUN: Record<string, SeriesPayload> = {
  r1: {
    round_steps: [1, 2, 3],
    round_metrics: {
      "core/mean_floors": [12.5, 18.0, 24.5],
      "core/win_rate": [0.1, 0.25, 0.4],
      "opt/approx_kl": [0.004, 0.003, 0.002],
      "sys/throughput_dec_s": [11000, 12000, 12500],
    },
  },
};

function setElementClientWidth(el: HTMLElement, width: number): void {
  Object.defineProperty(el, "clientWidth", {
    configurable: true,
    get: () => width,
  });
}

beforeEach(() => {
  mockCharts.length = 0;
  mockInit.mockClear();
  mockConnect.mockClear();
  clearColorCache();
  const root = document.documentElement;
  root.style.setProperty("--text", "rgb(230, 234, 239)");
  root.style.setProperty("--muted", "rgb(145, 153, 164)");
  root.style.setProperty("--grid", "rgba(152, 159, 168, 0.13)");
  root.style.setProperty("--border", "rgb(39, 45, 53)");
  root.style.setProperty("--tooltip-bg", "rgba(11, 16, 21, 0.96)");
  root.style.setProperty("--bg-card", "rgb(18, 22, 28)");
  root.style.setProperty("--accent", "rgb(56, 189, 248)");
  root.style.setProperty("--c-run-0", "rgb(56, 184, 246)");
});

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

describe("ChartsGrid rendering, width-bucket resize, and DOM listener cleanup", () => {
  it("renders empty states, grouped chart cards, latest values, collapse toggle, and imperative handle", () => {
    const onToggleGroupCollapse = vi.fn();
    const onHasZoomChange = vi.fn();
    const gridRef = createRef<ChartsGridHandle>();

    const { container, rerender } = render(
      <ChartsGrid
        ref={gridRef}
        activeTab="overview"
        runs={RUNS}
        selected={[]}
        seriesByRun={SERIES_BY_RUN}
        cfg={CFG}
        effectiveTheme="dark"
        smoothing={0.6}
        rawTraceMax={2}
        cols="auto"
        chartHeight={250}
        xScale="linear"
        yScale="linear"
        collapsedGroups={new Set()}
        onToggleGroupCollapse={onToggleGroupCollapse}
        onHasZoomChange={onHasZoomChange}
      />,
    );
    expect(screen.getByText("请先选择实验")).toBeTruthy();

    rerender(
      <ChartsGrid
        ref={gridRef}
        activeTab="overview"
        runs={RUNS}
        selected={["r1"]}
        seriesByRun={{}}
        cfg={CFG}
        effectiveTheme="dark"
        smoothing={0.6}
        rawTraceMax={2}
        cols="auto"
        chartHeight={250}
        xScale="linear"
        yScale="linear"
        collapsedGroups={new Set()}
        onToggleGroupCollapse={onToggleGroupCollapse}
        onHasZoomChange={onHasZoomChange}
      />,
    );
    expect(screen.getByText("暂无数据")).toBeTruthy();

    rerender(
      <ChartsGrid
        ref={gridRef}
        activeTab="overview"
        runs={RUNS}
        selected={["r1"]}
        seriesByRun={SERIES_BY_RUN}
        cfg={CFG}
        effectiveTheme="dark"
        smoothing={0.6}
        rawTraceMax={2}
        cols="2"
        chartHeight={280}
        xScale="linear"
        yScale="linear"
        collapsedGroups={new Set()}
        onToggleGroupCollapse={onToggleGroupCollapse}
        onHasZoomChange={onHasZoomChange}
      />,
    );

    expect(mockConnect).toHaveBeenCalledWith("autospire");
    expect(container.querySelector("#chartsGrid")?.classList.contains("grouped")).toBe(true);
    expect(container.querySelector("#chartsGrid")?.classList.contains("cols-fixed")).toBe(true);
    expect(document.documentElement.style.getPropertyValue("--grid-cols")).toBe("2");
    expect(document.documentElement.style.getPropertyValue("--chart-h")).toBe("280px");

    const cards = container.querySelectorAll(".chart-card");
    expect(cards.length).toBe(4);
    expect(mockCharts).toHaveLength(4);
    for (const chart of mockCharts) {
      expect(chart.group).toBe("autospire");
      expect(chart.setOption).toHaveBeenCalledTimes(1);
    }

    // Latest formatted values appear in chart card headers for single-run view.
    const floorsCard = container.querySelector('[data-chart-id="core_floors"]')!;
    expect(floorsCard.querySelector(".chart-latest")?.textContent).toBe("24.5");
    const winCard = container.querySelector('[data-chart-id="core_win"]')!;
    expect(winCard.querySelector(".chart-latest")?.textContent).toBe("40.0%");

    // Clicking group header calls onToggleGroupCollapse with group key.
    const firstGroupBtn = container.querySelector<HTMLButtonElement>(".chart-group-head")!;
    expect(firstGroupBtn.getAttribute("aria-expanded")).toBe("true");
    fireEvent.click(firstGroupBtn);
    expect(onToggleGroupCollapse).toHaveBeenCalledTimes(1);

    // Imperative handle resizeAll delegates to every mounted ECharts instance.
    for (const chart of mockCharts) chart.resize.mockClear();
    gridRef.current?.resizeAll();
    for (const chart of mockCharts) {
      expect(chart.resize).toHaveBeenCalledTimes(1);
    }
  });

  it("responds to ResizeObserver width-bucket changes by resizing and re-applying chart options while ignoring <2px jitter", () => {
    let obsCallback: ResizeObserverCallback | null = null;
    const observeSpy = vi.fn();
    const disconnectSpy = vi.fn();
    class FakeResizeObserver {
      constructor(cb: ResizeObserverCallback) {
        obsCallback = cb;
      }
      observe = observeSpy;
      unobserve = vi.fn();
      disconnect = disconnectSpy;
    }
    vi.stubGlobal("ResizeObserver", FakeResizeObserver);

    let rafId = 0;
    const rafQueue = new Map<number, FrameRequestCallback>();
    vi.stubGlobal(
      "requestAnimationFrame",
      vi.fn((cb: FrameRequestCallback) => {
        const id = ++rafId;
        rafQueue.set(id, cb);
        return id;
      }),
    );
    vi.stubGlobal(
      "cancelAnimationFrame",
      vi.fn((id: number) => {
        rafQueue.delete(id);
      }),
    );
    const flushRaf = () => {
      const pending = Array.from(rafQueue.entries());
      rafQueue.clear();
      for (const [, cb] of pending) cb(performance.now());
    };

    const { container } = render(
      <ChartsGrid
        activeTab="overview"
        runs={RUNS}
        selected={["r1"]}
        seriesByRun={SERIES_BY_RUN}
        cfg={CFG}
        effectiveTheme="dark"
        smoothing={0.6}
        rawTraceMax={2}
        cols="auto"
        chartHeight={250}
        xScale="linear"
        yScale="linear"
        collapsedGroups={new Set()}
        onToggleGroupCollapse={vi.fn()}
        onHasZoomChange={vi.fn()}
      />,
    );

    const grid = container.querySelector<HTMLDivElement>("#chartsGrid")!;
    expect(observeSpy).toHaveBeenCalledWith(grid);
    expect(obsCallback).not.toBeNull();

    // Establish initial width = 960px (bucket 24) and flush first resize tick.
    setElementClientWidth(grid, 960);
    for (const chart of mockCharts) setElementClientWidth(chart.el, 440);
    act(() => {
      obsCallback!([], {} as ResizeObserver);
      flushRaf();
    });

    for (const chart of mockCharts) {
      chart.resize.mockClear();
      chart.setOption.mockClear();
    }

    // Sub-2px jitter (960 -> 961) must be ignored without scheduling RAF or re-rendering.
    setElementClientWidth(grid, 961);
    act(() => {
      obsCallback!([], {} as ResizeObserver);
      flushRaf();
    });
    for (const chart of mockCharts) {
      expect(chart.resize).not.toHaveBeenCalled();
      expect(chart.setOption).not.toHaveBeenCalled();
    }

    // Cross width bucket boundary (960 -> 600, bucket 24 -> 15; box 440 -> 280):
    // must call chart.resize() AND trigger re-render calling chart.setOption().
    setElementClientWidth(grid, 600);
    for (const chart of mockCharts) setElementClientWidth(chart.el, 280);
    act(() => {
      obsCallback!([], {} as ResizeObserver);
      flushRaf();
    });
    for (const chart of mockCharts) {
      expect(chart.resize).toHaveBeenCalledTimes(1);
      expect(chart.setOption).toHaveBeenCalledTimes(1);
    }
  });

  it("detaches all 8 per-chart DOM listeners, disconnects ResizeObserver, cancels pending RAF, and disposes charts on unmount", () => {
    let obsCallback: ResizeObserverCallback | null = null;
    const disconnectSpy = vi.fn();
    class FakeResizeObserver {
      constructor(cb: ResizeObserverCallback) {
        obsCallback = cb;
      }
      observe = vi.fn();
      unobserve = vi.fn();
      disconnect = disconnectSpy;
    }
    vi.stubGlobal("ResizeObserver", FakeResizeObserver);

    let rafId = 0;
    const cancelRafSpy = vi.fn();
    vi.stubGlobal("requestAnimationFrame", vi.fn(() => ++rafId));
    vi.stubGlobal("cancelAnimationFrame", cancelRafSpy);

    type ListenerRec = {
      el: HTMLElement;
      type: string;
      listener: EventListenerOrEventListenerObject;
      capture: boolean;
    };
    const boxAdds: ListenerRec[] = [];
    const boxRemoves: ListenerRec[] = [];
    const origAdd = HTMLElement.prototype.addEventListener;
    const origRemove = HTMLElement.prototype.removeEventListener;
    const toCapture = (opts?: boolean | AddEventListenerOptions | EventListenerOptions): boolean =>
      typeof opts === "boolean" ? opts : Boolean(opts?.capture);

    vi.spyOn(HTMLElement.prototype, "addEventListener").mockImplementation(function (
      this: HTMLElement,
      type: string,
      listener: EventListenerOrEventListenerObject,
      options?: boolean | AddEventListenerOptions,
    ) {
      if (this.classList?.contains("echart-box")) {
        boxAdds.push({ el: this, type, listener, capture: toCapture(options) });
      }
      return origAdd.call(this, type, listener, options);
    });
    vi.spyOn(HTMLElement.prototype, "removeEventListener").mockImplementation(function (
      this: HTMLElement,
      type: string,
      listener: EventListenerOrEventListenerObject,
      options?: boolean | EventListenerOptions,
    ) {
      if (this.classList?.contains("echart-box")) {
        boxRemoves.push({ el: this, type, listener, capture: toCapture(options) });
      }
      return origRemove.call(this, type, listener, options);
    });

    const { container, unmount } = render(
      <ChartsGrid
        activeTab="overview"
        runs={RUNS}
        selected={["r1"]}
        seriesByRun={SERIES_BY_RUN}
        cfg={CFG}
        effectiveTheme="dark"
        smoothing={0.6}
        rawTraceMax={2}
        cols="auto"
        chartHeight={250}
        xScale="linear"
        yScale="linear"
        collapsedGroups={new Set()}
        onToggleGroupCollapse={vi.fn()}
        onHasZoomChange={vi.fn()}
      />,
    );

    const expectedTypes = [
      "pointermove",
      "pointerleave",
      "pointerdown",
      "wheel",
      "dblclick",
      "gesturestart",
      "gesturechange",
      "gestureend",
    ];
    expect(mockCharts).toHaveLength(4);
    for (const chart of mockCharts) {
      const typesForBox = boxAdds.filter((r) => r.el === chart.el).map((r) => r.type);
      for (const t of expectedTypes) {
        expect(typesForBox).toContain(t);
      }
    }
    expect(boxAdds).toHaveLength(4 * 8);

    // Queue a pending ResizeObserver RAF right before unmount to verify cancelAnimationFrame cleanup.
    const grid = container.querySelector<HTMLDivElement>("#chartsGrid")!;
    setElementClientWidth(grid, 800);
    obsCallback!([], {} as ResizeObserver);

    unmount();

    // Every single one of the 8 DOM listeners per chart box must be cleanly removed.
    expect(boxRemoves).toHaveLength(boxAdds.length);
    for (const added of boxAdds) {
      expect(
        boxRemoves.some(
          (rem) =>
            rem.el === added.el
            && rem.type === added.type
            && rem.listener === added.listener
            && rem.capture === added.capture,
        ),
      ).toBe(true);
    }

    // ResizeObserver disconnected, pending RAF cancelled, and every ECharts instance disposed.
    expect(disconnectSpy).toHaveBeenCalledTimes(1);
    expect(cancelRafSpy).toHaveBeenCalledTimes(1);
    for (const chart of mockCharts) {
      expect(chart.dispose).toHaveBeenCalledTimes(1);
    }
  });
});
