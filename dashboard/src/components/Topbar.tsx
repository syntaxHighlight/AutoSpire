import { Fragment } from "react";
import type { ThemeMode } from "../lib/colors";
import type { PlatformKeys } from "../lib/commands";
import type { TabSpec } from "../types/config";

interface TopbarProps {
  visibleTabs: TabSpec[];
  activeTab: string;
  onSelectTab: (tabId: string) => void;
  onToggleSidebar: () => void;
  hasZoom: boolean;
  onResetZoom: () => void;
  onOpenCommandPalette: () => void;
  platformKeys: PlatformKeys;
  statusText: string;
  settingsOpen: boolean;
  settingsHasBadge: boolean;
  settingsTitle: string;
  onToggleSettings: () => void;
  refreshing: boolean;
  onRefresh: () => void;
  themeMode: ThemeMode;
  onCycleTheme: () => void;
  onToggleShortcuts: () => void;
}

const THEME_TITLE: Record<ThemeMode, string> = {
  auto: "主题：跟随系统（点击切换深色 · T）",
  dark: "主题：深色（点击切换浅色 · T）",
  light: "主题：浅色（点击切换跟随系统 · T）",
};

export function Topbar({
  visibleTabs,
  activeTab,
  onSelectTab,
  onToggleSidebar,
  hasZoom,
  onResetZoom,
  onOpenCommandPalette,
  platformKeys,
  statusText,
  settingsOpen,
  settingsHasBadge,
  settingsTitle,
  onToggleSettings,
  refreshing,
  onRefresh,
  themeMode,
  onCycleTheme,
  onToggleShortcuts,
}: TopbarProps) {
  const inChartTab = activeTab !== "model" && activeTab !== "changelog";
  let prevGroup = "";

  return (
    <header className="topbar">
      <div className="top-left">
        <button
          type="button"
          className="icon-btn"
          id="toggleSidebarBtn"
          title="切换侧边栏 (B)"
          aria-label="切换侧边栏"
          onClick={onToggleSidebar}
        >
          <svg viewBox="0 0 24 24"><rect x="3" y="4" width="18" height="16" rx="2" /><path d="M9 4v16" /></svg>
        </button>
        <nav className="tabs" id="tabs">
          {visibleTabs.map((t) => {
            const needSep = Boolean(prevGroup && t.group && t.group !== prevGroup);
            if (t.group) prevGroup = t.group;
            return (
              <Fragment key={t.id}>
                {needSep && <span className="tab-sep" aria-hidden="true" />}
                <button
                  type="button"
                  className={`tab${activeTab === t.id ? " active" : ""}`}
                  onClick={() => onSelectTab(t.id)}
                >
                  {t.label}
                </button>
              </Fragment>
            );
          })}
        </nav>
      </div>

      <div className="top-actions">
        <button
          type="button"
          className="reset-zoom-btn"
          id="resetZoomBtn"
          style={{ display: inChartTab && hasZoom ? "inline-flex" : "none" }}
          title="重置所有图表缩放 (Z)"
          aria-label="重置缩放"
          onClick={onResetZoom}
        >
          <svg className="svg-ico" style={{ width: 13, height: 13 }} viewBox="0 0 24 24">
            <circle cx="11" cy="11" r="7" /><path d="m21 21-4.3-4.3M8 11h6" />
          </svg>
          <span>重置缩放</span>
        </button>

        <button
          type="button"
          className="cmd-trigger"
          id="cmdSearchBtn"
          title={`快速搜索指标、页面与实验 (${platformKeys.searchTitle})`}
          aria-label="搜索指标"
          onClick={onOpenCommandPalette}
        >
          <svg className="svg-ico" style={{ width: 13, height: 13 }} viewBox="0 0 24 24">
            <circle cx="11" cy="11" r="7" /><path d="m21 21-4.3-4.3" />
          </svg>
          <span className="cmd-trigger-label">搜索指标</span>
          <kbd className="kbd" id="cmdKbd">{platformKeys.searchKbd}</kbd>
        </button>

        <span id="statusText" className="status-pill">{statusText}</span>

        <button
          type="button"
          className={`icon-btn${settingsOpen ? " active" : ""}${settingsHasBadge ? " has-badge" : ""}`}
          id="settingsToggleBtn"
          title={settingsTitle}
          aria-label="图表显示设置"
          aria-expanded={settingsOpen}
          onClick={onToggleSettings}
        >
          <svg viewBox="0 0 24 24">
            <line x1="4" y1="6" x2="20" y2="6" /><circle cx="9" cy="6" r="2" />
            <line x1="4" y1="12" x2="20" y2="12" /><circle cx="15" cy="12" r="2" />
            <line x1="4" y1="18" x2="20" y2="18" /><circle cx="11" cy="18" r="2" />
          </svg>
          <span className="icon-btn-dot" aria-hidden="true" />
        </button>

        <button
          type="button"
          className={`icon-btn${refreshing ? " spinning" : ""}`}
          id="refreshBtn"
          title="立即刷新数据 (R)"
          aria-label="立即刷新数据"
          onClick={onRefresh}
        >
          <svg viewBox="0 0 24 24">
            <path d="M21 12a9 9 0 0 0-9-9 9.75 9.75 0 0 0-6.74 2.74L3 8" />
            <path d="M3 3v5h5" />
            <path d="M3 12a9 9 0 0 0 9 9 9.75 9.75 0 0 0 6.74-2.74L21 16" />
            <path d="M16 16h5v5" />
          </svg>
        </button>

        <button
          type="button"
          className="icon-btn"
          id="themeBtn"
          title={THEME_TITLE[themeMode]}
          aria-label={THEME_TITLE[themeMode]}
          onClick={onCycleTheme}
        >
          {themeMode === "auto" ? (
            <svg viewBox="0 0 24 24"><rect x="3" y="4" width="18" height="12" rx="2" /><path d="M8 20h8M12 16v4" /></svg>
          ) : themeMode === "light" ? (
            <svg viewBox="0 0 24 24"><circle cx="12" cy="12" r="4" /><path d="M12 2v2m0 16v2M4.93 4.93l1.41 1.41m11.32 11.32 1.41 1.41M2 12h2m16 0h2M6.34 17.66l-1.41 1.41M19.07 4.93l-1.41 1.41" /></svg>
          ) : (
            <svg viewBox="0 0 24 24"><path d="M12 3a6 6 0 0 0 9 9 9 9 0 1 1-9-9Z" /></svg>
          )}
        </button>

        <button
          type="button"
          className="icon-btn"
          id="shortcutHelpBtn"
          title="键盘快捷键说明 (?)"
          aria-label="键盘快捷键说明"
          onClick={onToggleShortcuts}
        >
          <svg viewBox="0 0 24 24">
            <circle cx="12" cy="12" r="9" />
            <path d="M9.5 9.5a2.5 2.5 0 0 1 4.8.8c0 1.7-2.3 2-2.3 3.4" />
            <circle cx="12" cy="17.2" r="0.6" fill="currentColor" />
          </svg>
        </button>
      </div>
    </header>
  );
}
