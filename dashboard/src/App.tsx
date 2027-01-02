import { useCallback, useRef } from "react";
import { BenchTable } from "./components/BenchTable";
import { ChangelogView } from "./components/ChangelogView";
import { ChartsGrid, type ChartsGridHandle } from "./components/ChartsGrid";
import { CommandPalette } from "./components/CommandPalette";
import { EvalTable } from "./components/EvalTable";
import { KpiStrip } from "./components/KpiStrip";
import { ModelGraphView } from "./components/ModelGraphView";
import { ShortcutModal } from "./components/ShortcutModal";
import { Sidebar } from "./components/Sidebar";
import { Topbar } from "./components/Topbar";
import { ViewSettingsBar } from "./components/ViewSettingsBar";
import { useDashboardData } from "./hooks/useDashboardData";
import { useDashboardNavigation } from "./hooks/useDashboardNavigation";
import { useDashboardPrefs } from "./hooks/useDashboardPrefs";

export function App() {
  const chartsRef = useRef<ChartsGridHandle>(null);

  const prefs = useDashboardPrefs();

  const closeDrawer = useCallback(() => prefs.setDrawerOpen(false), [prefs.setDrawerOpen]);
  const handleToggleSidebar = useCallback(
    () => prefs.toggleSidebarVisibility(() => chartsRef.current?.resizeAll()),
    [prefs.toggleSidebarVisibility],
  );
  const resetZoom = useCallback(() => chartsRef.current?.resetAllZoom(), []);
  const focusChart = useCallback((specId: string) => chartsRef.current?.focusChart(specId), []);

  const data = useDashboardData({
    pollMs: prefs.pollMs,
    onSingleSelectMobile: closeDrawer,
  });

  const handleRefresh = useCallback(() => {
    void data.refreshAll();
  }, [data.refreshAll]);

  const nav = useDashboardNavigation({
    cfg: data.cfg,
    configReady: data.configReady,
    bootReady: data.bootReady,
    runs: data.runs,
    selected: data.selected,
    seriesByRun: data.seriesByRun,
    visibleTabs: data.visibleTabs,
    drawerOpen: prefs.drawerOpen,
    onCloseDrawer: closeDrawer,
    onRefresh: handleRefresh,
    onCycleTheme: prefs.cycleThemeMode,
    onToggleSidebar: handleToggleSidebar,
    onToggleSettings: prefs.toggleSettings,
    onToggleAxisScale: prefs.toggleAxisScale,
    onExpandGroup: prefs.expandGroup,
    onSelectRun: data.handleSelectRun,
    onSelectRunAndFetch: data.selectRunAndFetch,
    onResetZoom: resetZoom,
    onFocusChart: focusChart,
  });

  return (
    <>
      <div
        className={`app${prefs.sidebarCollapsed ? " collapsed" : ""}${prefs.drawerOpen ? " drawer-open" : ""}`}
        id="appRoot"
      >
        <div className="drawer-backdrop" id="drawerBackdrop" onClick={closeDrawer} />

        <Sidebar
          ref={prefs.sidebarRef}
          runs={data.runs}
          selected={data.selected}
          seriesByRun={data.seriesByRun}
          cfg={data.cfg}
          sideTab={nav.sideTab}
          onSideTabChange={nav.setSideTab}
          ckptReloadToken={nav.ckptReloadToken}
          onSelectRun={data.handleSelectRun}
          onCloseDrawer={closeDrawer}
        />

        <div className="resizer" id="resizer" ref={prefs.resizerRef} onPointerDown={prefs.startSidebarResize} />

        <main className="main">
          <Topbar
            visibleTabs={data.visibleTabs}
            activeTab={nav.activeTab}
            onSelectTab={nav.switchTabById}
            onToggleSidebar={handleToggleSidebar}
            hasZoom={nav.hasZoom}
            onResetZoom={resetZoom}
            onOpenCommandPalette={nav.openCommandPalette}
            platformKeys={nav.platformKeys}
            statusText={data.statusText}
            settingsOpen={prefs.settingsOpen}
            settingsHasBadge={prefs.settingsHasBadge}
            settingsTitle={prefs.settingsTitle}
            onToggleSettings={prefs.toggleSettings}
            refreshing={data.refreshing}
            onRefresh={handleRefresh}
            themeMode={prefs.themeMode}
            onCycleTheme={prefs.cycleThemeMode}
            onToggleShortcuts={nav.toggleShortcuts}
          />

          <ViewSettingsBar
            open={prefs.settingsOpen}
            smoothing={prefs.smoothing}
            onSmoothingChange={prefs.setSmoothing}
            rawTraceMax={prefs.rawTraceMax}
            onRawTraceMaxChange={prefs.setRawTraceMax}
            cols={prefs.cols}
            onColsChange={prefs.setCols}
            chartHeight={prefs.chartHeight}
            onChartHeightChange={prefs.setChartHeight}
            pollMs={prefs.pollMs}
            onPollMsChange={prefs.setPollMs}
            xScale={prefs.xScale}
            onXScaleChange={prefs.setXScale}
            yScale={prefs.yScale}
            onYScaleChange={prefs.setYScale}
          />

          <div className="content" id="content">
            <KpiStrip activeTab={nav.activeTab} primaryRun={data.primaryRun} seriesByRun={data.seriesByRun} />
            <BenchTable activeTab={nav.activeTab} runs={data.runs} selected={data.selected} />
            <EvalTable activeTab={nav.activeTab} primaryRun={data.primaryRun} selectedCount={data.selected.length} cfg={data.cfg} />

            {nav.activeTab === "changelog" ? (
              <ChangelogView runs={data.runs} selected={data.selected} seriesByRun={data.seriesByRun} cfg={data.cfg} />
            ) : nav.activeTab === "model" ? (
              <ModelGraphView primaryRun={data.primaryRun} cfg={data.cfg} platformKeys={nav.platformKeys} />
            ) : (
              <ChartsGrid
                ref={chartsRef}
                activeTab={nav.activeTab}
                runs={data.runs}
                selected={data.selected}
                seriesByRun={data.seriesByRun}
                cfg={data.cfg}
                effectiveTheme={prefs.effectiveTheme}
                smoothing={prefs.smoothing}
                rawTraceMax={prefs.rawTraceMax}
                cols={prefs.cols}
                chartHeight={prefs.chartHeight}
                xScale={prefs.xScale}
                yScale={prefs.yScale}
                collapsedGroups={prefs.collapsedGroups}
                onToggleGroupCollapse={prefs.toggleGroupCollapse}
                onHasZoomChange={nav.setHasZoom}
              />
            )}
          </div>
        </main>
      </div>

      <CommandPalette
        open={nav.cmdOpen}
        catalog={nav.commandCatalog}
        onClose={() => nav.setCmdOpen(false)}
        onExecute={nav.handleExecuteCommand}
      />

      <ShortcutModal
        open={nav.shortcutOpen}
        platformKeys={nav.platformKeys}
        onClose={() => nav.setShortcutOpen(false)}
      />
    </>
  );
}
