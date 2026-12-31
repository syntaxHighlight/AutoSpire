function renderMain() {
  renderTabs();
  renderKpiStrip();
  renderBenchTable();
  renderEvalTable();
  renderCharts();
}

function getSeriesMaxPoints() {
  return (typeof window !== 'undefined' && window.matchMedia && window.matchMedia('(max-width: 900px)').matches) ? 480 : 1200;
}

function buildRunStamp(id) {
  const r = state.runs.find(item => item.id === id);
  return r ? `${id}:${r.updated_at ?? ''}:${r.latest_round ?? ''}:${r.file_bytes ?? ''}` : id;
}

function buildSeriesStamp() {
  return state.selected.map(buildRunStamp).join('|');
}

function getCachedSeries(id, maxPts) {
  const entry = state.seriesCache.get(id);
  const stamp = buildRunStamp(id);
  if (entry && entry.stamp === stamp && entry.maxPts === maxPts) return entry.data;
  return null;
}

async function fetchSeriesAndRender({ force = false } = {}) {
  if (!state.selected.length) {
    state.seriesByRun = {};
    state.lastSeriesStamp = '';
    renderMain();
    return;
  }
  const selectedIds = state.selected.slice();
  const maxPts = getSeriesMaxPoints();
  const targetStamp = selectedIds.map(buildRunStamp).join('|');
  const nextSeries = {};
  const missingIds = [];
  for (const id of selectedIds) {
    const hit = force ? null : getCachedSeries(id, maxPts);
    if (hit) nextSeries[id] = hit;
    else missingIds.push(id);
  }
  if (!missingIds.length) {
    if (state.seriesAbortCtrl) {
      try { state.seriesAbortCtrl.abort(); } catch (_) {}
      state.seriesAbortCtrl = null;
    }
    state.seriesSeq++;
    state.inflightSeriesStamp = '';
    state.seriesByRun = nextSeries;
    state.lastSeriesStamp = targetStamp;
    renderSidebar();
    renderMain();
    return;
  }
  if (state.seriesAbortCtrl) {
    try { state.seriesAbortCtrl.abort(); } catch (_) {}
    state.seriesAbortCtrl = null;
  }
  const seq = ++state.seriesSeq;
  state.inflightSeriesStamp = targetStamp;
  const controller = typeof AbortController !== 'undefined' ? new AbortController() : null;
  state.seriesAbortCtrl = controller;
  const q = encodeURIComponent(missingIds.join(','));
  try {
    const fetchOpts = controller ? { cache: 'no-store', signal: controller.signal } : { cache: 'no-store' };
    const res = await fetch(`/api/series?runs=${q}&max_points=${maxPts}`, fetchOpts);
    if (!res.ok) throw new Error(`/api/series HTTP ${res.status}`);
    const data = await res.json();
    if (seq !== state.seriesSeq) return;
    if (!data || typeof data.series !== 'object') throw new Error('Invalid /api/series payload');
    for (const id of missingIds) {
      if (data.series[id]) {
        state.seriesCache.set(id, { stamp: buildRunStamp(id), maxPts, data: data.series[id] });
        nextSeries[id] = data.series[id];
      }
    }
    const merged = {};
    for (const id of state.selected) {
      if (nextSeries[id]) merged[id] = nextSeries[id];
      else {
        const hit = getCachedSeries(id, maxPts);
        if (hit) merged[id] = hit;
      }
    }
    state.seriesByRun = merged;
    if (buildSeriesStamp() === targetStamp) {
      state.lastSeriesStamp = targetStamp;
    }
    renderSidebar();
    renderMain();
  } finally {
    if (seq === state.seriesSeq) {
      state.inflightSeriesStamp = '';
      if (state.seriesAbortCtrl === controller) state.seriesAbortCtrl = null;
    }
  }
}

async function refreshAll({ fromPoll = false } = {}) {
  if (fromPoll && typeof document !== 'undefined' && document.hidden) return;
  if (state.refreshing) return;
  state.refreshing = true;
  const refreshBtn = document.getElementById('refreshBtn');
  refreshBtn.classList.add('spinning');
  try {
    if (CHARTS.length === 0) {
      await loadDashboardConfig();
      if (CHARTS.length > 0) renderTabs();
    }
    const res = await fetch('/api/runs', { cache: 'no-store' });
    if (!res.ok) throw new Error(`/api/runs HTTP ${res.status}`);
    const data = await res.json();
    if (!data || !Array.isArray(data.runs)) throw new Error('Invalid /api/runs payload');
    state.runs = data.runs;
    const validIds = new Set(state.runs.map(r => r.id));
    state.selected = state.selected.filter(id => validIds.has(id));
    if (!state.selected.length && state.runs.length) {
      state.selected = [state.runs[0].id];
    }
    renderSidebar();
    const stamp = buildSeriesStamp();
    const maxPts = getSeriesMaxPoints();
    const needsSeries = stamp !== state.lastSeriesStamp
      || state.selected.some(id => !state.seriesByRun[id] && !getCachedSeries(id, maxPts));
    if (needsSeries) {
      if (stamp !== state.inflightSeriesStamp) {
        await fetchSeriesAndRender();
      }
    } else {
      renderTabs();
      renderKpiStrip();
      renderBenchTable();
      renderEvalTable();
    }
    const now = new Date();
    document.getElementById('statusText').textContent = now.toTimeString().slice(0, 8);
  } catch (err) {
    if (err && err.name === 'AbortError') return;
    console.error('Dashboard refresh failed:', err);
    document.getElementById('statusText').textContent = '刷新失败';
  } finally {
    state.refreshing = false;
    refreshBtn.classList.remove('spinning');
  }
}

function resetPoll() {
  if (state.pollTimer) clearInterval(state.pollTimer);
  state.pollTimer = state.pollMs > 0 ? setInterval(() => refreshAll({ fromPoll: true }), state.pollMs) : null;
}

let _renderChartsRaf = 0;
function scheduleRenderCharts() {
  if (_renderChartsRaf) return;
  _renderChartsRaf = requestAnimationFrame(() => {
    _renderChartsRaf = 0;
    renderCharts();
  });
}

function syncSettingsSummary() {
  const btn = document.getElementById('settingsToggleBtn');
  if (!btn) return;
  const pollLabel = state.pollMs > 0 ? `每 ${state.pollMs / 1000} 秒` : '已暂停';
  const logParts = [];
  if (state.xScale === 'log') logParts.push('X 对数');
  if (state.yScale === 'log') logParts.push('Y 对数');
  const hasNonDefault = logParts.length > 0 || state.cols !== 'auto' || state.pollMs === 0;
  btn.classList.toggle('has-badge', hasNonDefault);
  const summary = [`平滑 ${state.smoothing.toFixed(2)}`, pollLabel, ...logParts].join(' · ');
  btn.title = `图表显示设置 (S) · ${summary}`;
}

function setViewSettingsOpen(open, { persist = true } = {}) {
  const bar = document.getElementById('viewSettingsBar');
  const btn = document.getElementById('settingsToggleBtn');
  if (!bar || !btn) return;
  const next = Boolean(open);
  bar.classList.toggle('open', next);
  btn.classList.toggle('active', next);
  btn.setAttribute('aria-expanded', next ? 'true' : 'false');
  if (persist) localStorage.setItem('autospire.settingsOpen', next ? '1' : '0');
}

function toggleViewSettings() {
  const bar = document.getElementById('viewSettingsBar');
  setViewSettingsOpen(!(bar && bar.classList.contains('open')));
}

function switchTabById(tabId) {
  const visibleTabs = getVisibleTabs();
  if (!visibleTabs.some(t => t.id === tabId)) return;
  state.tab = tabId;
  syncTabHash();
  renderTabs();
  renderMain();
}

function cycleThemeMode() {
  const order = ['auto', 'dark', 'light'];
  const next = order[(order.indexOf(state.themeMode) + 1) % order.length];
  applyTheme(next);
}

function toggleAxisScale(axis) {
  if (axis === 'x') {
    state.xScale = state.xScale === 'log' ? 'linear' : 'log';
    localStorage.setItem('autospire.xScale', state.xScale);
    const sel = document.getElementById('xScaleSelect');
    if (sel) sel.value = state.xScale;
  } else {
    state.yScale = state.yScale === 'log' ? 'linear' : 'log';
    localStorage.setItem('autospire.yScale', state.yScale);
    const sel = document.getElementById('yScaleSelect');
    if (sel) sel.value = state.yScale;
  }
  syncSettingsSummary();
  renderCharts();
}

function toggleSidebarVisibility() {
  const root = document.getElementById('appRoot');
  if (!root) return;
  if (window.matchMedia && window.matchMedia('(max-width: 900px)').matches) {
    root.classList.toggle('drawer-open');
  } else {
    root.classList.toggle('collapsed');
    requestAnimationFrame(() => {
      for (const inst of getChartInstances()) inst.resize();
    });
  }
}

let _cmdOpen = false;
let _cmdCatalog = null;
let _cmdItems = [];
let _cmdActiveIdx = 0;
let _shortcutOpen = false;

function getTabLabel(tabId) {
  return TABS.find(t => t.id === tabId)?.label || tabId;
}

function buildCommandCatalog() {
  const items = [];
  for (const spec of getEffectiveCharts()) {
    const tabLabel = getTabLabel(spec.tab);
    const groupId = spec.group || '';
    const groupLabel = groupId ? getChartGroupLabel(spec.tab, groupId) : '';
    const keyPart = spec.key || spec.field || '';
    const series = state.selected.length ? buildChartSeries(spec) : [];
    const hasData = series.length > 0;
    let latestText = '';
    if (series.length === 1) {
      const ys = series[0].ys;
      for (let i = ys.length - 1; i >= 0; i--) {
        if (ys[i] !== null && Number.isFinite(ys[i])) { latestText = fmtVal(ys[i], spec.fmt); break; }
      }
    }
    const subtitle = [tabLabel, groupLabel, keyPart].filter(Boolean).join(' · ');
    items.push({
      kind: 'chart',
      id: 'chart:' + spec.id,
      title: spec.title,
      subtitle,
      badge: tabLabel,
      value: latestText,
      spec,
      tabId: spec.tab,
      hasData,
      searchText: `${spec.title} ${keyPart} ${spec.id} ${tabLabel} ${groupLabel} ${spec.tab} 指标 图表`.toLowerCase(),
    });
  }

  getVisibleTabs().forEach((t, idx) => {
    const shortcut = idx < 9 ? String(idx + 1) : (idx === 9 ? '0' : '');
    items.push({
      kind: 'tab',
      id: 'tab:' + t.id,
      title: t.label,
      subtitle: shortcut ? `切换标签页 · 快捷键 ${shortcut}` : '切换标签页',
      badge: '页面',
      value: '',
      tabId: t.id,
      hasData: true,
      searchText: `${t.label} ${t.id} 页面 标签页 tab`.toLowerCase(),
    });
  });

  for (const r of state.runs) {
    const statusLabel = r.completed ? '已完成' : (r.active ? '运行中' : '已停止');
    items.push({
      kind: 'run',
      id: 'run:' + r.id,
      title: r.name,
      subtitle: `R${r.latest_round}${r.target_rounds ? '/' + r.target_rounds : ''} · ${statusLabel}`,
      badge: '实验',
      value: state.selected.includes(r.id) ? '已选中' : '',
      runId: r.id,
      hasData: true,
      searchText: `${r.name} ${r.id} ${statusLabel} 实验 run`.toLowerCase(),
    });
  }
  return items;
}

function searchCommandItems(query = '', catalog = null) {
  const tokens = String(query || '').trim().toLowerCase().split(/\s+/).filter(Boolean);
  const items = Array.isArray(catalog) ? catalog : buildCommandCatalog();

  if (!tokens.length) {
    const charts = items.filter(it => it.kind === 'chart' && it.hasData).slice(0, 14);
    const tabs = items.filter(it => it.kind === 'tab');
    const runs = items.filter(it => it.kind === 'run').slice(0, 6);
    return [...charts, ...tabs, ...runs];
  }

  const scored = [];
  for (const item of items) {
    if (!tokens.every(tok => item.searchText.includes(tok))) continue;
    const titleLow = item.title.toLowerCase();
    const qFull = tokens.join(' ');
    let score = 0;
    if (titleLow === qFull) score += 120;
    else if (titleLow.startsWith(qFull)) score += 80;
    else if (titleLow.includes(qFull)) score += 50;
    else score += 20;
    if (item.kind === 'chart') score += 12;
    if (item.hasData) score += 15;
    scored.push({ item, score });
  }
  scored.sort((a, b) => b.score - a.score || a.item.title.localeCompare(b.item.title, 'zh-CN'));
  return scored.slice(0, 36).map(x => x.item);
}

function jumpToChart(spec) {
  if (!spec) return;
  const stayOnOverview = state.tab === 'overview' && Boolean(spec.overview);
  if (!stayOnOverview && spec.tab && state.tab !== spec.tab) {
    switchTabById(spec.tab);
  }
  expandChartGroupForSpec(spec);
  const focusCard = () => {
    const grid = document.getElementById('chartsGrid');
    const escId = (typeof CSS !== 'undefined' && typeof CSS.escape === 'function') ? CSS.escape(spec.id) : spec.id;
    const card = grid?.querySelector?.(`.chart-card[data-chart-id="${escId}"]`)
      || state.charts.get(spec.id)?.card;
    if (!card) return;
    if (typeof card.scrollIntoView === 'function') {
      card.scrollIntoView({ behavior: 'smooth', block: 'center' });
    }
    card.classList.remove('spotlight');
    void card.offsetWidth;
    card.classList.add('spotlight');
    setTimeout(() => card.classList.remove('spotlight'), 1900);
  };
  requestAnimationFrame(focusCard);
}

function renderCommandPaletteList() {
  const listEl = document.getElementById('cmdList');
  const countEl = document.getElementById('cmdCount');
  if (!listEl) return;
  if (!_cmdItems.length) {
    listEl.innerHTML = '<div class="empty" style="padding:26px 12px">未找到匹配的指标、页面或实验</div>';
    if (countEl) countEl.textContent = '0 项结果';
    return;
  }
  _cmdActiveIdx = Math.max(0, Math.min(_cmdActiveIdx, _cmdItems.length - 1));
  const kindTitles = { chart: '指标图表', tab: '页面标签', run: '实验列表' };
  const htmlParts = [];
  let lastKind = '';
  _cmdItems.forEach((item, idx) => {
    if (item.kind !== lastKind) {
      lastKind = item.kind;
      htmlParts.push(`<div class="cmd-group-label">${esc(kindTitles[item.kind] || item.kind)}</div>`);
    }
    const dim = item.kind === 'chart' && !item.hasData ? ' style="opacity:0.55"' : '';
    htmlParts.push(`
      <button type="button" class="cmd-item${idx === _cmdActiveIdx ? ' active' : ''}" data-cmd-idx="${idx}"${dim}>
        <div class="cmd-item-main">
          <div class="cmd-item-title">${esc(item.title)}</div>
          <div class="cmd-item-sub">${esc(item.subtitle)}${item.kind === 'chart' && !item.hasData ? ' · 当前实验无此指标数据' : ''}</div>
        </div>
        <div class="cmd-item-right">
          ${item.value ? `<span class="cmd-item-val">${esc(item.value)}</span>` : ''}
          <span class="cmd-item-badge">${esc(item.badge)}</span>
        </div>
      </button>
    `);
  });
  listEl.innerHTML = htmlParts.join('');
  if (countEl) countEl.textContent = `${_cmdItems.length} 项结果`;
  for (const btn of listEl.querySelectorAll('.cmd-item')) {
    btn.addEventListener('click', (e) => {
      const idx = parseInt(btn.getAttribute('data-cmd-idx'), 10);
      if (Number.isFinite(idx)) executeCommandItem(_cmdItems[idx], { multi: e.shiftKey });
    });
  }
  const activeEl = listEl.querySelector(`.cmd-item[data-cmd-idx="${_cmdActiveIdx}"]`);
  if (activeEl && typeof activeEl.scrollIntoView === 'function') {
    activeEl.scrollIntoView({ block: 'nearest' });
  }
}

function executeCommandItem(item, { multi = false } = {}) {
  if (!item) return;
  closeCommandPalette();
  if (item.kind === 'chart') {
    jumpToChart(item.spec);
  } else if (item.kind === 'tab') {
    switchTabById(item.tabId);
  } else if (item.kind === 'run') {
    selectRun(item.runId, { multi });
  }
}

function openCommandPalette(initialQuery = '') {
  closeShortcutModal();
  const backdrop = document.getElementById('cmdPaletteBackdrop');
  const input = document.getElementById('cmdInput');
  if (!backdrop || !input) return;
  _cmdOpen = true;
  _cmdCatalog = buildCommandCatalog();
  backdrop.classList.add('open');
  input.value = initialQuery;
  _cmdItems = searchCommandItems(initialQuery, _cmdCatalog);
  _cmdActiveIdx = 0;
  renderCommandPaletteList();
  requestAnimationFrame(() => {
    input.focus?.();
    input.select?.();
  });
}

function closeCommandPalette() {
  const backdrop = document.getElementById('cmdPaletteBackdrop');
  _cmdOpen = false;
  _cmdCatalog = null;
  if (backdrop) backdrop.classList.remove('open');
}

function detectIsMacPlatform(nav) {
  const n = nav !== undefined ? nav : (typeof navigator !== 'undefined' ? navigator : null);
  if (!n) return false;
  const plat = String(n.userAgentData?.platform || n.platform || n.userAgent || '');
  return /Mac|iPhone|iPad|iPod/i.test(plat);
}

function getPlatformKeys(isMac) {
  return isMac
    ? { isMac: true, mod: '⌘', alt: '⌥', searchKbd: '⌘K', searchTitle: '⌘K' }
    : { isMac: false, mod: 'Ctrl', alt: 'Alt', searchKbd: 'Ctrl+K', searchTitle: 'Ctrl+K' };
}

function applyPlatformShortcutLabels(isMac = detectIsMacPlatform()) {
  const keys = getPlatformKeys(isMac);
  const cmdKbd = document.getElementById('cmdKbd');
  if (cmdKbd) cmdKbd.textContent = keys.searchKbd;
  const cmdBtn = document.getElementById('cmdSearchBtn');
  if (cmdBtn) cmdBtn.setAttribute('title', `快速搜索指标、页面与实验 (${keys.searchTitle})`);
  const modal = document.getElementById('shortcutModal');
  if (modal && typeof modal.querySelectorAll === 'function') {
    for (const el of modal.querySelectorAll('[data-mod-key]')) {
      el.textContent = keys.mod;
    }
    for (const el of modal.querySelectorAll('[data-alt-key]')) {
      el.textContent = keys.alt;
    }
    for (const el of modal.querySelectorAll('[data-search-kbd]')) {
      el.textContent = keys.searchKbd;
    }
  }
  return keys;
}

function normalizeWheelPixels(delta, deltaMode) {
  const val = Number(delta) || 0;
  if (deltaMode === 1) return val * 16;
  if (deltaMode === 2) return val * 400;
  return val;
}

function resolveWheelZoomIntent(e) {
  const primary = Boolean(e?.ctrlKey || e?.metaKey);
  const altOnly = Boolean(!primary && e?.altKey);
  if (!primary && !altOnly) return null;
  return {
    zoomX: !e?.shiftKey,
    zoomY: !(primary && e?.altKey),
  };
}

function resolveWheelZoomDelta(e) {
  const dy = normalizeWheelPixels(e?.deltaY, e?.deltaMode);
  const dx = normalizeWheelPixels(e?.deltaX, e?.deltaMode);
  if (e?.shiftKey && Math.abs(dy) < 0.5 && Math.abs(dx) > 0) return dx;
  if (Math.abs(dy) >= 0.05) return dy;
  return 0;
}

function computeWheelZoomFactor(zoomDelta) {
  const clamped = Math.max(-36, Math.min(36, Number(zoomDelta) || 0));
  return Math.exp(clamped * 0.014);
}

function resolveWheelPanDelta(e) {
  let dx = normalizeWheelPixels(e?.deltaX, e?.deltaMode);
  let dy = normalizeWheelPixels(e?.deltaY, e?.deltaMode);
  if (Math.abs(dx) < 0.5 && e?.shiftKey && Math.abs(dy) >= 0.5) {
    dx = dy;
    dy = 0;
  }
  return { dx, dy };
}

function resolveChartWheelPan(e, { hasXZoom = false, hasYZoom = false } = {}) {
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

function openShortcutModal() {
  closeCommandPalette();
  const backdrop = document.getElementById('shortcutModalBackdrop');
  if (!backdrop) return;
  _shortcutOpen = true;
  backdrop.classList.add('open');
}

function closeShortcutModal() {
  const backdrop = document.getElementById('shortcutModalBackdrop');
  _shortcutOpen = false;
  if (backdrop) backdrop.classList.remove('open');
}

function isEditableTarget(target) {
  if (!target) return false;
  const tag = String(target.tagName || '').toUpperCase();
  return tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT' || Boolean(target.isContentEditable);
}

function handleGlobalKeydown(e) {
  if (!e) return false;
  const key = String(e.key || '');
  const low = key.toLowerCase();

  if ((e.metaKey || e.ctrlKey) && !e.altKey && low === 'k') {
    if (typeof e.preventDefault === 'function') e.preventDefault();
    if (_cmdOpen) closeCommandPalette();
    else openCommandPalette('');
    return true;
  }

  if (key === 'Escape') {
    if (_cmdOpen) { closeCommandPalette(); return true; }
    if (_shortcutOpen) { closeShortcutModal(); return true; }
    const root = document.getElementById('appRoot');
    if (root?.classList?.contains('drawer-open')) {
      root.classList.remove('drawer-open');
      return true;
    }
    if (!isEditableTarget(e.target) && hasAnyZoom()) {
      resetAllZoom();
      return true;
    }
    return false;
  }

  if (_cmdOpen) return false;
  if (_shortcutOpen) {
    if (key === '?') {
      if (typeof e.preventDefault === 'function') e.preventDefault();
      closeShortcutModal();
      return true;
    }
    return false;
  }

  if (isEditableTarget(e.target) || e.metaKey || e.ctrlKey || e.altKey) return false;

  if (key === '/') {
    if (typeof e.preventDefault === 'function') e.preventDefault();
    openCommandPalette('');
    return true;
  }
  if (key === '?') {
    if (typeof e.preventDefault === 'function') e.preventDefault();
    openShortcutModal();
    return true;
  }
  if (/^[0-9]$/.test(key)) {
    const visibleTabs = getVisibleTabs();
    const idx = key === '0' ? 9 : parseInt(key, 10) - 1;
    if (visibleTabs[idx]) {
      switchTabById(visibleTabs[idx].id);
      return true;
    }
    return false;
  }
  if (key === '[' || key === ']') {
    const visibleTabs = getVisibleTabs();
    const curIdx = Math.max(0, visibleTabs.findIndex(t => t.id === state.tab));
    const nextIdx = (curIdx + (key === ']' ? 1 : -1) + visibleTabs.length) % visibleTabs.length;
    if (visibleTabs[nextIdx]) {
      switchTabById(visibleTabs[nextIdx].id);
      return true;
    }
    return false;
  }
  if (low === 'r') { refreshAll(); return true; }
  if (low === 't') { cycleThemeMode(); return true; }
  if (low === 'b') { toggleSidebarVisibility(); return true; }
  if (low === 's' || key === ',') { toggleViewSettings(); return true; }
  if (low === 'x') { toggleAxisScale('x'); return true; }
  if (low === 'y') { toggleAxisScale('y'); return true; }
  if (low === 'z') {
    if (hasAnyZoom()) { resetAllZoom(); return true; }
    return false;
  }
  return false;
}

function bindDragResize({ resizerId, cssVar, storageKey, defaultVal, minVal, maxVal, cursor, computeVal, readFinal }) {
  const saved = parseInt(localStorage.getItem(storageKey) || String(defaultVal), 10);
  if (saved >= minVal && saved <= maxVal) document.documentElement.style.setProperty(cssVar, saved + 'px');
  const resizer = document.getElementById(resizerId);
  if (!resizer) return;
  let dragging = false;
  const stop = () => {
    if (!dragging) return;
    dragging = false;
    resizer.classList.remove('dragging');
    document.body.style.cursor = '';
    const v = Math.round(readFinal());
    if (v >= minVal) localStorage.setItem(storageKey, String(v));
  };
  resizer.addEventListener('pointerdown', (e) => {
    dragging = true;
    resizer.classList.add('dragging');
    document.body.style.cursor = cursor;
    e.preventDefault();
  });
  window.addEventListener('pointermove', (e) => {
    if (!dragging) return;
    document.documentElement.style.setProperty(cssVar, computeVal(e) + 'px');
  });
  window.addEventListener('pointerup', stop);
  window.addEventListener('pointercancel', stop);
}

bindDragResize({
  resizerId: 'resizer', cssVar: '--sidebar-w', storageKey: 'autospire.sidebarW',
  defaultVal: 288, minVal: 224, maxVal: 520, cursor: 'col-resize',
  computeVal: (e) => Math.max(224, Math.min(520, e.clientX)),
  readFinal: () => document.getElementById('sidebar').getBoundingClientRect().width,
});

(function initCfgResize() {
  const sidebar = document.getElementById('sidebar');
  const resizer = document.getElementById('cfgResizer');
  if (!sidebar || !resizer) return;
  const storageKey = 'autospire.cfgManualH';
  const saved = parseInt(localStorage.getItem(storageKey) || '', 10);
  if (Number.isFinite(saved) && saved >= 88 && saved <= 720) {
    sidebar.classList.add('manual-cfg-h');
    document.documentElement.style.setProperty('--cfg-h', saved + 'px');
  }
  let dragging = false;
  const stop = () => {
    if (!dragging) return;
    dragging = false;
    resizer.classList.remove('dragging');
    document.body.style.cursor = '';
    const v = Math.round(document.getElementById('cfgPanel')?.getBoundingClientRect().height || 0);
    if (v >= 88) localStorage.setItem(storageKey, String(v));
  };
  resizer.addEventListener('pointerdown', (e) => {
    dragging = true;
    sidebar.classList.add('manual-cfg-h');
    resizer.classList.add('dragging');
    document.body.style.cursor = 'row-resize';
    e.preventDefault();
  });
  resizer.addEventListener('dblclick', () => {
    sidebar.classList.remove('manual-cfg-h');
    document.documentElement.style.removeProperty('--cfg-h');
    localStorage.removeItem(storageKey);
    syncCfgAutoHeight();
  });
  window.addEventListener('pointermove', (e) => {
    if (!dragging) return;
    const rect = sidebar.getBoundingClientRect();
    const h = Math.max(88, Math.min(Math.max(140, Math.floor(rect.height * 0.78)), Math.round(rect.bottom - e.clientY)));
    document.documentElement.style.setProperty('--cfg-h', h + 'px');
  });
  window.addEventListener('pointerup', stop);
  window.addEventListener('pointercancel', stop);
  if (typeof ResizeObserver !== 'undefined') {
    const sideObs = new ResizeObserver(() => syncCfgAutoHeight());
    sideObs.observe(sidebar);
  }
})();

let _resizeRaf = 0;
let _resizeLegendTimer = 0;
let _lastGridWidth = 0;
const gridResizeObserver = new ResizeObserver(() => {
  const gridEl = document.getElementById('chartsGrid');
  const nextW = gridEl ? (gridEl.clientWidth || 0) : 0;
  if (nextW <= 0 || Math.abs(nextW - _lastGridWidth) < 2) return;
  _lastGridWidth = nextW;
  if (!_resizeRaf) {
    _resizeRaf = requestAnimationFrame(() => {
      _resizeRaf = 0;
      for (const inst of getChartInstances()) inst.resize();
    });
  }
  if (_resizeLegendTimer) clearTimeout(_resizeLegendTimer);
  _resizeLegendTimer = setTimeout(() => {
    _resizeLegendTimer = 0;
    if (state.charts.size) renderCharts();
  }, 120);
});
gridResizeObserver.observe(document.getElementById('chartsGrid'));

document.getElementById('toggleSidebarBtn').addEventListener('click', toggleSidebarVisibility);
document.getElementById('closeDrawerBtn').addEventListener('click', () => {
  document.getElementById('appRoot').classList.remove('drawer-open');
});
document.getElementById('drawerBackdrop').addEventListener('click', () => {
  document.getElementById('appRoot').classList.remove('drawer-open');
});

const runSearchEl = document.getElementById('runSearch');
const searchBoxEl = document.getElementById('searchBox');
const syncSearchUi = () => {
  if (searchBoxEl) searchBoxEl.classList.toggle('has-value', Boolean(state.search));
};
runSearchEl.addEventListener('input', (e) => {
  state.search = e.target.value;
  syncSearchUi();
  renderSidebar();
});
runSearchEl.addEventListener('keydown', (e) => {
  if (e.key === 'Escape' && state.search) {
    state.search = '';
    runSearchEl.value = '';
    syncSearchUi();
    renderSidebar();
  }
});
document.getElementById('runSearchClear').addEventListener('click', () => {
  state.search = '';
  runSearchEl.value = '';
  syncSearchUi();
  renderSidebar();
  runSearchEl.focus();
});
document.getElementById('compareClearBtn').addEventListener('click', () => {
  if (state.selected.length > 1) selectRun(state.selected[0], { multi: false });
});

setViewSettingsOpen(localStorage.getItem('autospire.settingsOpen') === '1', { persist: false });
document.getElementById('settingsToggleBtn').addEventListener('click', toggleViewSettings);

document.getElementById('cmdSearchBtn').addEventListener('click', () => openCommandPalette(''));
applyPlatformShortcutLabels();
const cmdBackdropEl = document.getElementById('cmdPaletteBackdrop');
const cmdInputEl = document.getElementById('cmdInput');
cmdBackdropEl.addEventListener('click', (e) => {
  if (e.target === cmdBackdropEl) closeCommandPalette();
});
cmdInputEl.addEventListener('input', (e) => {
  _cmdItems = searchCommandItems(e.target.value, _cmdCatalog);
  _cmdActiveIdx = 0;
  renderCommandPaletteList();
});
cmdInputEl.addEventListener('keydown', (e) => {
  if (e.key === 'ArrowDown') {
    e.preventDefault();
    if (_cmdItems.length) {
      _cmdActiveIdx = (_cmdActiveIdx + 1) % _cmdItems.length;
      renderCommandPaletteList();
    }
  } else if (e.key === 'ArrowUp') {
    e.preventDefault();
    if (_cmdItems.length) {
      _cmdActiveIdx = (_cmdActiveIdx - 1 + _cmdItems.length) % _cmdItems.length;
      renderCommandPaletteList();
    }
  } else if (e.key === 'Enter') {
    e.preventDefault();
    if (_cmdItems[_cmdActiveIdx]) {
      executeCommandItem(_cmdItems[_cmdActiveIdx], { multi: e.shiftKey });
    }
  }
});

const shortcutBackdropEl = document.getElementById('shortcutModalBackdrop');
document.getElementById('shortcutHelpBtn').addEventListener('click', () => {
  if (_shortcutOpen) closeShortcutModal();
  else openShortcutModal();
});
document.getElementById('shortcutCloseBtn').addEventListener('click', closeShortcutModal);
shortcutBackdropEl.addEventListener('click', (e) => {
  if (e.target === shortcutBackdropEl) closeShortcutModal();
});
document.addEventListener('keydown', handleGlobalKeydown);

document.getElementById('smoothSlider').addEventListener('input', (e) => {
  state.smoothing = parseFloat(e.target.value);
  document.getElementById('smoothVal').textContent = state.smoothing.toFixed(2);
  syncSettingsSummary();
  scheduleRenderCharts();
});
function fmtRawTraceMax(v) {
  if (v <= 0) return '关闭';
  if (v >= 9) return '全部显示';
  return '≤' + v + ' 条';
}
const rawTraceSlider = document.getElementById('rawTraceSlider');
const rawTraceVal = document.getElementById('rawTraceVal');
rawTraceSlider.value = String(state.rawTraceMax);
rawTraceVal.textContent = fmtRawTraceMax(state.rawTraceMax);
rawTraceSlider.addEventListener('input', (e) => {
  state.rawTraceMax = parseInt(e.target.value, 10) || 0;
  rawTraceVal.textContent = fmtRawTraceMax(state.rawTraceMax);
  localStorage.setItem('autospire.rawTraceMax', String(state.rawTraceMax));
  scheduleRenderCharts();
});
document.getElementById('sideTabCfg').addEventListener('click', () => {
  state.sideTab = 'cfg';
  syncSidePanelTabs();
});
document.getElementById('sideTabCkpt').addEventListener('click', () => {
  state.sideTab = 'ckpt';
  syncSidePanelTabs();
});
document.getElementById('ckptRefreshBtn').addEventListener('click', () => {
  loadSidebarCheckpoints(true);
});
const colsSlider = document.getElementById('colsSlider');
const colsVal = document.getElementById('colsVal');
if (colsSlider && colsVal) {
  colsSlider.value = state.cols === 'auto' ? '0' : state.cols;
  colsVal.textContent = formatColsLabel(state.cols);
  colsSlider.addEventListener('input', (e) => {
    state.cols = normalizeCols(e.target.value);
    colsVal.textContent = formatColsLabel(state.cols);
    localStorage.setItem('autospire.cols', state.cols);
    syncSettingsSummary();
    applyGridLayout();
    scheduleRenderCharts();
  });
}
const heightSelect = document.getElementById('heightSelect');
heightSelect.value = String(state.chartHeight);
heightSelect.addEventListener('change', (e) => {
  state.chartHeight = parseInt(e.target.value, 10);
  localStorage.setItem('autospire.chartHeight', String(state.chartHeight));
  applyGridLayout();
});
document.getElementById('pollSelect').addEventListener('change', (e) => {
  state.pollMs = parseInt(e.target.value, 10);
  syncSettingsSummary();
  resetPoll();
});
const xScaleSelect = document.getElementById('xScaleSelect');
if (xScaleSelect) {
  xScaleSelect.value = state.xScale;
  xScaleSelect.addEventListener('change', (e) => {
    state.xScale = e.target.value === 'log' ? 'log' : 'linear';
    localStorage.setItem('autospire.xScale', state.xScale);
    syncSettingsSummary();
    renderCharts();
  });
}
const yScaleSelect = document.getElementById('yScaleSelect');
if (yScaleSelect) {
  yScaleSelect.value = state.yScale;
  yScaleSelect.addEventListener('change', (e) => {
    state.yScale = e.target.value === 'log' ? 'log' : 'linear';
    localStorage.setItem('autospire.yScale', state.yScale);
    syncSettingsSummary();
    renderCharts();
  });
}
document.getElementById('refreshBtn').addEventListener('click', () => refreshAll());
document.addEventListener('visibilitychange', () => {
  if (!document.hidden && state.pollMs > 0) refreshAll();
});
document.getElementById('resetZoomBtn').addEventListener('click', resetAllZoom);
document.getElementById('themeBtn').addEventListener('click', cycleThemeMode);
const systemThemeMql = window.matchMedia ? window.matchMedia('(prefers-color-scheme: light)') : null;
if (systemThemeMql && typeof systemThemeMql.addEventListener === 'function') {
  systemThemeMql.addEventListener('change', () => {
    if (state.themeMode === 'auto') applyTheme('auto', { persist: false });
  });
}
window.addEventListener('hashchange', () => {
  const nextTab = readTabFromHash() || 'overview';
  if (nextTab !== state.tab) {
    state.tab = nextTab;
    renderTabs();
    renderMain();
  }
});

applyTheme(state.themeMode, { persist: false, rerender: false });
syncSettingsSummary();

loadDashboardConfig().then(async () => {
  const hashTab = readTabFromHash();
  if (hashTab) state.tab = hashTab;
  renderTabs();
  await refreshAll();
  resetPoll();
  const params = typeof window.location !== 'undefined' && window.location.search
    ? new URLSearchParams(window.location.search)
    : null;
  const openExp = params ? params.get('open_checkpoints') : null;
  if (openExp) {
    if (window.history && window.history.replaceState) {
      params.delete('open_checkpoints');
      const qs = params.toString();
      window.history.replaceState({}, '', window.location.pathname + (qs ? '?' + qs : '') + (window.location.hash || ''));
    }
    await openCheckpointsForExperiment(openExp);
  }
});
