function syncTabHash() {
  if (typeof window.location === 'undefined' || !window.history?.replaceState) return;
  const targetHash = state.tab === 'overview' ? '' : '#' + state.tab;
  if ((window.location.hash || '') !== targetHash) {
    window.history.replaceState(null, '', (window.location.pathname || '/') + (window.location.search || '') + targetHash);
  }
}

function readTabFromHash() {
  if (typeof window.location === 'undefined' || !window.location.hash) return null;
  const id = window.location.hash.slice(1).trim();
  return TABS.some(t => t.id === id) ? id : null;
}

function isBootstrapOnlyRunMeta(run) {
  if (!run) return false;
  const hasBootstrapKpi = run.kpi?.bootstrap_policy_kl != null;
  const hasRlKpi = run.kpi?.mean_floors != null || run.kpi?.win_rate != null;
  const hasEval = Boolean(
    (run.eval_count && run.eval_count > 0)
    || (run.latest_eval_by_char && Object.keys(run.latest_eval_by_char).length),
  );
  return hasBootstrapKpi && !hasRlKpi && !hasEval;
}

function getVisibleTabs() {
  if (!state.selected.length) return TABS;
  const tabsWithCharts = new Set();
  for (const spec of getEffectiveCharts()) {
    if (!spec.tab || tabsWithCharts.has(spec.tab)) continue;
    if (buildChartSeries(spec).length > 0) tabsWithCharts.add(spec.tab);
  }
  let hasEval = tabsWithCharts.has('eval');
  let hasChangelog = false;
  for (const id of state.selected) {
    const run = state.runs.find(r => r.id === id);
    const data = state.seriesByRun[id];
    if (
      (run?.latest_eval_by_char && Object.keys(run.latest_eval_by_char).length)
      || (run?.eval_count && run.eval_count > 0)
      || (Array.isArray(data?.eval_steps) && data.eval_steps.length)
    ) {
      hasEval = true;
    }
    if (
      (Array.isArray(data?.adjustments) && data.adjustments.length)
      || (data?.config && Object.keys(data.config).length)
      || (run?.adjustment_count && run.adjustment_count > 0)
      || (run?.config && Object.keys(run.config).length)
    ) {
      hasChangelog = true;
    }
    if (!data) {
      if (!run) return TABS;
      if (isBootstrapOnlyRunMeta(run)) {
        for (const tabId of ['opt', 'sys']) tabsWithCharts.add(tabId);
      } else if (run.round_count > 0 || run.kpi?.mean_floors != null || run.kpi?.win_rate != null) {
        for (const tabId of ['core', 'chars', 'opt', 'critic', 'signal', 'sys']) tabsWithCharts.add(tabId);
      } else if (!hasEval && !(run.benchmark && Object.keys(run.benchmark).length)) {
        return TABS;
      }
    }
  }
  const visible = TABS.filter((t) => {
    if (t.id === 'overview' || t.id === 'model') return true;
    if (t.id === 'eval') return hasEval;
    if (t.id === 'changelog') return hasChangelog;
    return tabsWithCharts.has(t.id);
  });
  return visible.length ? visible : TABS.slice(0, 1);
}

function renderTabs() {
  const visibleTabs = getVisibleTabs();
  if (visibleTabs.length && !visibleTabs.some(t => t.id === state.tab)) {
    state.tab = visibleTabs[0].id;
    syncTabHash();
  }
  const el = document.getElementById('tabs');
  el.innerHTML = '';
  let prevGroup = '';
  for (const t of visibleTabs) {
    if (prevGroup && t.group && t.group !== prevGroup) {
      const sep = document.createElement('span');
      sep.className = 'tab-sep';
      sep.setAttribute('aria-hidden', 'true');
      el.appendChild(sep);
    }
    if (t.group) prevGroup = t.group;
    const btn = document.createElement('button');
    btn.className = 'tab' + (state.tab === t.id ? ' active' : '');
    btn.textContent = t.label;
    btn.onclick = () => {
      state.tab = t.id;
      syncTabHash();
      renderTabs();
      renderMain();
    };
    el.appendChild(btn);
  }
}

function selectRun(runId, { multi = false } = {}) {
  const idx = state.selected.indexOf(runId);
  if (multi) {
    if (idx >= 0) {
      if (state.selected.length > 1) state.selected.splice(idx, 1);
    } else {
      state.selected.push(runId);
    }
  } else {
    state.selected = [runId];
  }
  if (!state.selected.length && state.runs.length) state.selected = [runId];
  const maxPts = getSeriesMaxPoints();
  const cached = {};
  let allCached = true;
  for (const id of state.selected) {
    const hit = getCachedSeries(id, maxPts);
    if (hit) cached[id] = hit;
    else allCached = false;
  }
  state.seriesByRun = cached;
  renderSidebar();
  if (!multi && window.matchMedia && window.matchMedia('(max-width: 900px)').matches) {
    document.getElementById('appRoot').classList.remove('drawer-open');
  }
  if (allCached) {
    if (state.seriesAbortCtrl) {
      try { state.seriesAbortCtrl.abort(); } catch (_) {}
      state.seriesAbortCtrl = null;
    }
    state.seriesSeq++;
    state.inflightSeriesStamp = '';
    state.lastSeriesStamp = buildSeriesStamp();
    renderMain();
    return;
  }
  state.lastSeriesStamp = '';
  renderTabs();
  renderKpiStrip();
  renderBenchTable();
  renderEvalTable();
  fetchSeriesAndRender().catch((err) => {
    if (err && err.name === 'AbortError') return;
    console.error('Failed to fetch series:', err);
    const statusEl = document.getElementById('statusText');
    if (statusEl) statusEl.textContent = '加载失败';
  });
}

function evaluationKpi(run) {
  const latest = run.latest_eval;
  const course = latest ? latest.panel === 'curriculum' : Boolean(run.config?.curriculum);
  return {
    label: course ? '课程贪心胜率（角色等权）' : '角色等权贪心胜率',
    rate: course ? latest?.curriculum_mean_win_rate : latest?.mean_win_rate,
    panel: course ? '课程评估' : '留出评估',
  };
}

function renderSidebar() {
  const list = document.getElementById('runList');
  const compareBar = document.getElementById('compareBar');
  const compareCount = document.getElementById('compareCount');
  if (compareBar && compareCount) {
    const multi = state.selected.length > 1;
    compareBar.classList.toggle('visible', multi);
    if (multi) compareCount.textContent = `对比中 · ${state.selected.length} 项`;
  }
  const q = state.search.trim().toLowerCase();
  const filtered = state.runs.filter(r => !q || r.name.toLowerCase().includes(q));
  const sig = JSON.stringify([
    q,
    state.selected,
    filtered.map(r => {
      const eta = getRunEta(r);
      return [
        r.id, r.name, r.active, r.completed, r.latest_round, r.target_rounds,
        r.round_count, r.eval_count,
        r.config && r.config.model_spec,
        r.config && r.config.active_parameter_count,
        r.config && r.config.parameter_count,
        r.kpi?.win_rate, r.latest_eval?.panel, r.latest_eval?.mean_win_rate, r.latest_eval?.curriculum_mean_win_rate, r.kpi?.bootstrap_policy_kl,
        r.benchmark && r.benchmark.measured_rounds,
        r.benchmark && r.benchmark.committed_policy_decisions_per_second,
        eta ? fmtDuration(eta.seconds) : '',
        runColor(r.id),
      ];
    }),
  ]);
  if (sig === state.lastSidebarSig) {
    renderConfigPanel();
    return;
  }
  state.lastSidebarSig = sig;
  const prevTop = list.scrollTop;
  list.innerHTML = '';
  if (!filtered.length) {
    list.innerHTML = '<div class="empty" style="padding:20px">无匹配实验</div>';
  }
  for (const r of filtered) {
    const checked = state.selected.includes(r.id);
    const isPrimary = state.selected[0] === r.id;
    const card = document.createElement('div');
    card.className = 'run-item' + (checked ? ' selected' : '') + (isPrimary ? ' primary' : '');
    const pct = r.target_rounds ? Math.min(100, (r.latest_round / r.target_rounds) * 100) : 0;
    const evaluation = evaluationKpi(r);
    const ms = formatModelScale(r.config);
    const eta = getRunEta(r);
    const etaLabel = eta ? fmtDuration(eta.seconds) : '';
    const msTip = [ms.detail, ms.params, eta ? `预计剩余 ~${etaLabel}（${eta.modelLabel}）` : ''].filter(Boolean).join(' · ');
    const statusCls = r.completed ? 'done' : (r.active ? 'live' : 'idle');
    const statusLabel = r.completed ? '已完成' : (r.active ? '运行中' : '已停止');
    const isBootstrap = isBootstrapOnlyRunMeta(r);
    const rightMeta = r.benchmark?.measured_rounds != null
      ? fmtVal(r.benchmark.committed_policy_decisions_per_second, 'num1') + ' dec/s'
      : (isBootstrap
        ? `策略 KL ${fmtVal(r.kpi?.bootstrap_policy_kl, 'num3')}`
        : (r.eval_count ? `${evaluation.label} ${fmtVal(evaluation.rate, 'pct')}` : `训练通关率 ${fmtVal(r.kpi?.win_rate, 'pct')}`));
    const leftProgress = isBootstrap
      ? `第 ${esc(r.latest_round)}${r.target_rounds ? '/' + esc(r.target_rounds) : ''} 轮`
      : `R${esc(r.latest_round)}${r.target_rounds ? '/' + esc(r.target_rounds) : ''}`;
    const leftMeta = `${leftProgress}${!r.target_rounds && ms.short ? ' · ' + esc(ms.short) : ''}${etaLabel ? ' · 剩余 ~' + esc(etaLabel) : ''}`;
    card.innerHTML = `
      <div class="run-head">
        <input type="checkbox" ${checked ? 'checked' : ''} aria-label="对比 ${esc(r.name)}">
        <span class="run-swatch" style="background:${runColor(r.id)}"></span>
        <span class="run-name" title="${esc(r.name)}">${esc(r.name)}</span>
        <span class="badge ${statusCls}">${statusLabel}</span>
      </div>
      <div class="run-meta">
        <span title="${esc(msTip)}">${leftMeta}</span>
        <span>${rightMeta}</span>
      </div>
      ${r.target_rounds ? `<div class="prog-bar"><div class="prog-fill" style="width:${pct.toFixed(1)}%"></div></div>` : ''}
    `;
    card.onclick = (e) => {
      const multi = e.target.tagName === 'INPUT' || e.metaKey || e.ctrlKey;
      selectRun(r.id, { multi });
    };
    list.appendChild(card);
  }
  list.scrollTop = prevTop;
  renderConfigPanel();
}

function syncCfgAutoHeight() {
  const sidebar = document.getElementById('sidebar');
  const panel = document.getElementById('cfgPanel');
  const grid = document.getElementById('cfgGrid');
  if (!sidebar || !panel || !grid || panel.style.display === 'none') return;
  if (sidebar.classList.contains('manual-cfg-h')) return;
  const sideH = sidebar.getBoundingClientRect().height || 0;
  if (sideH <= 0) return;
  const headEl = panel.querySelector('.cfg-head');
  const headH = headEl ? headEl.getBoundingClientRect().height + 8 : 34;
  const wasHidden = grid.style.display === 'none';
  if (wasHidden) grid.style.display = '';
  const gridH = grid.scrollHeight || 0;
  if (wasHidden) grid.style.display = 'none';
  if (gridH <= 0) return;
  const maxH = Math.max(140, Math.floor(sideH * 0.7));
  const targetH = Math.max(140, Math.min(maxH, Math.ceil(headH + gridH + 18)));
  document.documentElement.style.setProperty('--cfg-auto-h', targetH + 'px');
}

function buildConfigKeyToGroupMap() {
  const keyToGroup = new Map();
  for (const grp of CONFIG_GROUPS) {
    if (!grp || !grp.id || !Array.isArray(grp.keys)) continue;
    for (const k of grp.keys) keyToGroup.set(k, grp.id);
  }
  return keyToGroup;
}

function groupConfigItems(items, getGroupId, { includeModelGroup = false } = {}) {
  const groupDefs = [
    ...(includeModelGroup ? [{ id: 'model', label: '模型规模' }] : []),
    ...CONFIG_GROUPS,
    { id: 'other', label: '其他参数' },
  ];
  const buckets = new Map(groupDefs.map(g => [g.id, { label: g.label, items: [] }]));
  for (const item of items) {
    const gid = getGroupId(item) || 'other';
    if (!buckets.has(gid)) buckets.set(gid, { label: gid, items: [] });
    buckets.get(gid).items.push(item);
  }
  const activeGroups = Array.from(buckets.values()).filter(g => g.items.length > 0);
  return {
    groups: activeGroups,
    useHeaders: CONFIG_GROUPS.length > 0 && activeGroups.length >= 2,
  };
}

function renderConfigPanel() {
  const panel = document.getElementById('cfgPanel');
  const resizer = document.getElementById('cfgResizer');
  const grid = document.getElementById('cfgGrid');
  const primary = state.runs.find(r => r.id === state.selected[0]);
  const hasCfg = !!(primary && primary.config && Object.keys(primary.config).length);
  const cfgSig = primary ? primary.id + ':' + JSON.stringify(primary.config || {}) : '';
  if (cfgSig === state.lastCfgSig) return;
  state.lastCfgSig = cfgSig;
  if (!primary) {
    panel.style.display = 'none';
    if (resizer) resizer.style.display = 'none';
    return;
  }
  const prevTop = panel.scrollTop;
  panel.style.display = 'block';
  if (resizer) resizer.style.display = 'flex';
  if (!hasCfg) {
    grid.innerHTML = '<div style="font-size:11.5px;color:var(--muted);padding:4px 0">暂无配置</div>';
    syncSidePanelTabs();
    syncCfgAutoHeight();
    return;
  }
  const c = primary.config;
  const ms = formatModelScale(c);
  const rows = [];
  if (ms.detail) rows.push({ key: '_model_detail', group: 'model', label: '模型结构', value: ms.detail });
  if (ms.params) rows.push({ key: '_model_params', group: 'model', label: '参数量 (活跃/总)', value: ms.params });

  const keyToGroup = buildConfigKeyToGroupMap();
  const consumedKeys = new Set(CONFIG_SIDEBAR_EXCLUDE);
  for (const item of CONFIG_LAYOUT) {
    if (typeof item === 'string') {
      consumedKeys.add(item);
      if (c[item] !== undefined && c[item] !== null) {
        rows.push({ key: item, group: keyToGroup.get(item) || 'other', label: CONFIG_LABELS[item] || item, value: formatConfigValue(c[item]) });
      }
    } else if (item && Array.isArray(item.keys) && item.keys.length >= 2) {
      for (const k of item.keys) consumedKeys.add(k);
      const vals = item.keys.map(k => c[k]);
      if (vals.some(v => v !== undefined && v !== null)) {
        const sep = item.sep || '/';
        const gid = keyToGroup.get(item.keys[0]) || 'other';
        rows.push({
          key: item.keys.join('+'),
          group: gid,
          label: item.label || item.keys.join(` ${sep} `),
          value: vals.map(v => (v != null ? formatConfigValue(v) : '—')).join(` ${sep} `),
        });
      }
    } else if (item && item.key && item.mode === 'count') {
      consumedKeys.add(item.key);
      const raw = c[item.key];
      if (raw !== undefined && raw !== null) {
        rows.push({
          key: item.key,
          group: keyToGroup.get(item.key) || 'other',
          label: item.label || CONFIG_LABELS[item.key] || item.key,
          value: String(Array.isArray(raw) ? raw.length : 1),
        });
      }
    }
  }
  for (const key of Object.keys(c).sort()) {
    if (consumedKeys.has(key) || CONFIG_HIDDEN.has(key)) continue;
    const val = c[key];
    if (val === undefined || val === null) continue;
    rows.push({ key, group: keyToGroup.get(key) || 'other', label: CONFIG_LABELS[key] || key, value: formatConfigValue(val) });
  }
  const { groups: activeGroups, useHeaders } = groupConfigItems(rows, r => r.group, { includeModelGroup: true });
  if (useHeaders) {
    grid.innerHTML = activeGroups.map(g => (
      `<div class="cfg-group-head">${esc(g.label)}</div>`
      + g.items.map(r => `<div class="cfg-k">${esc(r.label)}</div><div class="cfg-v" title="${esc(r.value)}">${esc(r.value)}</div>`).join('')
    )).join('');
  } else {
    grid.innerHTML = rows.map(r => `<div class="cfg-k">${esc(r.label)}</div><div class="cfg-v" title="${esc(r.value)}">${esc(r.value)}</div>`).join('');
  }
  panel.scrollTop = prevTop;
  syncSidePanelTabs();
  syncCfgAutoHeight();
}

function renderKpiStrip() {
  const el = document.getElementById('kpiStrip');
  const primary = state.tab === 'overview' ? state.runs.find(r => r.id === state.selected[0]) : null;
  let html = '';
  if (primary) {
    const k = primary.kpi || {};
    const evaluation = evaluationKpi(primary);
    const evalRound = primary.latest_eval?.round;
    const ms = formatModelScale(primary.config);
    const moeNote = primary.config?.model_moe_layers != null
      ? (primary.config?.model_scene_moe_layers != null
        ? ` · 角色/场景 MoE ${primary.config.model_moe_layers}/${primary.config.model_scene_moe_layers} 层`
        : ` · MoE ${primary.config.model_moe_layers} 层`)
      : '';
    const modelSub = ms.active && ms.total
      ? `活跃 ${ms.active} / 总计 ${ms.total}${moeNote}`
      : (ms.total ? `总参数 ${ms.total}` : ms.detail);
    const pct = primary.target_rounds ? Math.min(100, (primary.latest_round / primary.target_rounds) * 100) : null;
    const floorSubParts = [`最高 ${fmtVal(k.max_floors, 'int')} 层`];
    if (k.terminal_runs != null) floorSubParts.push(`${fmtVal(k.terminal_runs, 'int')} 终局`);
    const perfSubParts = [];
    if (k.gpu_peak_gib != null) perfSubParts.push(`峰值显存 ${fmtVal(k.gpu_peak_gib, 'gib')}`);
    if (k.round_interval_s != null) perfSubParts.push(`单轮耗时 ${fmtVal(k.round_interval_s, 'sec')}`);
    const hasModelScale = Boolean(ms.spec || ms.params);
    const eta = getRunEta(primary);
    const etaDur = eta ? fmtDuration(eta.seconds) : '';
    const etaClock = eta ? fmtEtaClock(eta.seconds) : '';
    const progSubParts = [];
    if (primary.target_rounds) progSubParts.push(`目标 ${esc(primary.target_rounds)}`);
    progSubParts.push(fmtDuration(k.elapsed_seconds));
    if (etaDur) progSubParts.push(`剩余 ~${esc(etaDur)}`);
    const progSubTitle = eta
      ? `预计 ${etaClock || '—'} 完成 · 仅基于轮次时间轨迹（${eta.modelLabel}）`
      : '';
    const isBootstrap = isBootstrapOnlyRunMeta(primary);
    const cards = isBootstrap
      ? [
        {
          label: '离线预热进度',
          val: `第 ${esc(primary.latest_round)} 轮`,
          sub: progSubParts.join(' · '),
          subTitle: progSubTitle,
          prog: pct,
        },
        ...(hasModelScale ? [{ label: '模型规模', val: esc(ms.spec || ms.params), sub: esc(modelSub) }] : []),
        { label: '离线预热策略 KL 散度', val: fmtVal(k.bootstrap_policy_kl, 'num4'), sub: '前向 KL · 离线软标签目标' },
        {
          label: '决策吞吐',
          val: `${fmtVal(k.throughput_dec_s, 'num1')}<span class="kpi-unit">dec/s</span>`,
          sub: perfSubParts.join(' · ') || '—',
        },
      ]
      : [
        {
          label: '训练进度',
          val: `R${esc(primary.latest_round)}`,
          sub: progSubParts.join(' · '),
          subTitle: progSubTitle,
          prog: pct,
        },
        ...(hasModelScale
          ? [{ label: '模型规模', val: esc(ms.spec || ms.params), sub: esc(modelSub) }]
          : [{ label: 'Critic 解释方差', val: fmtVal(k.critic_ev, 'num3'), sub: '—' }]),
        { label: evaluation.label, val: fmtVal(evaluation.rate, 'pct'), sub: evalRound != null ? `${evaluation.panel} R${esc(evalRound)}` : '暂无评估' },
        { label: '训练平均楼层', val: fmtVal(k.mean_floors, 'num1'), sub: floorSubParts.join(' · ') },
        { label: '训练通关率', val: fmtVal(k.win_rate, 'pct'), sub: `一幕 / 二幕首领 ${fmtVal(k.act1_boss_win_rate, 'pct')} / ${fmtVal(k.act2_boss_win_rate, 'pct')}` },
        {
          label: '决策吞吐',
          val: `${fmtVal(k.throughput_dec_s, 'num1')}<span class="kpi-unit">dec/s</span>`,
          sub: perfSubParts.join(' · ') || '—',
        },
      ];
    html = cards.map(c => `
      <div class="kpi">
        <div class="kpi-label">${c.label}</div>
        <div class="kpi-value">${c.val}</div>
        <div class="kpi-sub"${c.subTitle ? ` title="${esc(c.subTitle)}"` : ''}>${c.sub}</div>
        ${c.prog != null ? `<div class="kpi-prog"><div class="kpi-prog-fill" style="width:${c.prog.toFixed(1)}%"></div></div>` : ''}
      </div>
    `).join('');
  }
  el.style.display = html ? '' : 'none';
  if (html === state.lastKpiHtml) return;
  state.lastKpiHtml = html;
  el.innerHTML = html;
}

function setHtmlPreservingScroll(wrap, html, lastKey) {
  wrap.style.display = html ? '' : 'none';
  if (html === state[lastKey]) return;
  const prevScrollLeft = wrap.querySelector('.section-card')?.scrollLeft || 0;
  state[lastKey] = html;
  wrap.innerHTML = html;
  const nextCard = wrap.querySelector('.section-card');
  if (nextCard && prevScrollLeft) nextCard.scrollLeft = prevScrollLeft;
}

function renderBenchTable() {
  const wrap = document.getElementById('benchTableWrap');
  const runs = state.runs.filter(r => state.selected.includes(r.id) && r.benchmark && Object.keys(r.benchmark).length);
  let html = '';
  if (runs.length && ['overview', 'sys'].includes(state.tab)) {
    const fields = ['opening_sha256', 'warmup_rounds', 'measured_rounds', 'drain_rounds', 'groups_per_round', 'group_size'];
    const mismatch = runs.length > 1 && runs.some(({benchmark: b}) =>
      fields.some(key => b[key] == null || b[key] !== runs[0].benchmark[key]));
    const rows = runs.map(r => {
      const b = r.benchmark || {}, g = r.gpu || {};
      return `<tr><td>${esc(r.name)}</td><td>${esc(String(b.opening_sha256 || '').slice(0, 8))}</td>
        <td>${fmtVal(b.warmup_rounds, 'int')} / ${fmtVal(b.measured_rounds, 'int')} / ${fmtVal(b.drain_rounds, 'int')}</td>
        <td>${fmtVal(b.groups_per_round, 'int')} × ${fmtVal(b.group_size, 'int')}</td>
        <td>${fmtVal(b.committed_policy_decisions_per_second, 'num1')}</td>
        <td>${fmtVal(b.capture_decisions_per_second, 'num1')}</td>
        <td>${fmtVal(b.update_decisions_per_second, 'num1')}</td>
        <td>${fmtVal(g['utilization.gpu'], 'num1')}</td>
        <td>${fmtVal(g['memory.used'], 'int')}</td>
        <td>${fmtVal(g['power.draw'], 'num1')}</td></tr>`;
    }).join('');
    html = `<div class="section-card">
      <div class="section-head"><div class="section-title">基准对比</div>
      ${mismatch ? '<span class="section-warn">基准条件不一致，不可直接对比</span>' : ''}</div>
      <table class="eval-table"><thead><tr><th>实验</th><th>开局</th><th>预热/测量/尾轮</th><th>组配置</th><th>提交 (dec/s)</th><th>采集 (dec/s)</th>
      <th>更新 (dec/s)</th><th>GPU (%)</th><th>显存 (MiB)</th><th>功耗 (W)</th></tr></thead><tbody>${rows}</tbody></table></div>`;
  }
  setHtmlPreservingScroll(wrap, html, 'lastBenchHtml');
}

function curriculumCells(entry) {
  const gate = entry.curriculum;
  if (!gate) return '<td colspan="6">等待升阶判定</td>';
  const cascade = Array.isArray(gate.cascade) && gate.cascade.length > 1
    ? ` (A${gate.cascade[0].ascension}→A${gate.next_ascension})`
    : '';
  const status = gate.promoted
    ? (gate.forced_by_win_rate ? `高速升至 A${gate.next_ascension}${cascade}` : `升至 A${gate.next_ascension}`)
    : gate.passed ? `连续达标 ${gate.consecutive_passes} 次`
    : formatConfigValue(gate.reasons);
  const peak = gate.peak_eval_win_rate != null ? fmtVal(gate.peak_eval_win_rate, 'pct') : '—';
  const backoff = gate.in_backoff ? '回退中' : '正常';
  const promoRound = gate.promoted_round != null ? `R${esc(gate.promoted_round)}` : '—';
  return `<td>${esc(status)}</td>
    <td>${fmtVal(gate.win_rate, 'pct')} (${esc(entry.wins)}/${esc(entry.valid_runs)})</td>
    <td>${esc(entry.valid_runs)}/${fmtVal(gate.attempts, 'int')}</td>
    <td>${peak}</td>
    <td>${backoff}</td>
    <td>${promoRound}</td>`;
}

function renderEvalTable() {
  const wrap = document.getElementById('evalTableWrap');
  let html = '';
  if (state.tab === 'overview' || state.tab === 'eval') {
    const primary = state.runs.find(r => r.id === state.selected[0]);
    const map = primary && primary.latest_eval_by_char;
    if (map && Object.keys(map).length) {
      const course = primary.latest_eval?.panel === 'curriculum';
      const headings = course
        ? '<th>升阶判定</th><th>胜率（胜/有效）</th><th>有效/计划</th><th>当前阶峰值</th><th>健康状态</th><th>上次升阶</th>'
        : '<th>平均楼层</th><th>最高楼层</th><th>一幕首领胜率</th><th>二幕首领胜率</th><th>通关率</th>';
      const rowsHtml = sortedChars(map).map(ch => {
        const e = map[ch];
        const col = Object.hasOwn(CHAR_COLORS, ch) ? CHAR_COLORS[ch] : 'var(--accent)';
        return `<tr>
          <td><span class="char-pill"><span class="char-dot" style="background:${col}"></span>${esc(ch)}</span></td>
          <td>R${esc(e.round)}</td><td>A${esc(e.ascension)}</td>
          ${course ? curriculumCells(e) : `<td>${fmtVal(e.mean_floors, 'num1')}</td><td>${fmtVal(e.max_floors, 'int')}</td>
          <td>${fmtVal(e.boss_rate, 'pct')}</td><td>${fmtVal(e.boss2_rate, 'pct')}</td><td>${fmtVal(e.win_rate, 'pct')} (${esc(e.wins)}/${esc(e.valid_runs)})</td>`}
        </tr>`;
      }).join('');
      const titleSuffix = state.selected.length > 1 ? ` · ${esc(primary.name)}` : '';
      html = `<div class="section-card">
        <div class="section-head">
          <div class="section-title" title="${esc(primary.name)}">最新${course ? "课程评估 · 各角色当前进阶" : "留出评估"}${titleSuffix}</div>
        </div>
        <table class="eval-table">
          <thead><tr><th>角色</th><th>轮次</th><th>评估进阶</th>${headings}</tr></thead>
          <tbody>${rowsHtml}</tbody>
        </table></div>`;
    }
  }
  setHtmlPreservingScroll(wrap, html, 'lastEvalHtml');
}

function isAuthRequiredResponse(res) {
  const ct = (res.headers && res.headers.get && res.headers.get('content-type')) || '';
  return res.type === 'opaqueredirect' || res.status === 0 || res.status === 401 || res.status === 403
    || (res.ok && ct && !ct.includes('application/json'));
}

function renderAuthGate({ message, authUrl, variant = 'compact' }) {
  const preview = variant === 'model'
    ? `
      <div class="auth-skel-card">
        <div class="auth-skel-row"><div class="auth-skel-node"></div><div class="auth-skel-node"></div></div>
        <div class="auth-skel-row"><div class="auth-skel-node"></div></div>
        <div class="auth-skel-row"><div class="auth-skel-node"></div><div class="auth-skel-node"></div><div class="auth-skel-node"></div></div>
      </div>`
    : variant === 'changelog'
      ? `
        <div class="auth-skel-card">
          <div class="auth-skel-bar" style="width:36%"></div>
          <div class="auth-skel-bar" style="width:82%"></div>
          <div class="auth-skel-bar" style="width:64%"></div>
        </div>
        <div class="auth-skel-card">
          <div class="auth-skel-bar" style="width:28%"></div>
          <div class="auth-skel-bar" style="width:74%"></div>
        </div>`
      : `
        <div class="auth-skel-card">
          <div class="auth-skel-bar" style="width:42%"></div>
          <div class="auth-skel-row">
            <div class="auth-skel-bar" style="width:72px;height:22px;border-radius:6px"></div>
            <div class="auth-skel-bar" style="width:86px;height:22px;border-radius:6px"></div>
          </div>
          <div class="auth-skel-bar" style="width:34%;margin-top:4px"></div>
          <div class="auth-skel-row">
            <div class="auth-skel-bar" style="width:80px;height:22px;border-radius:6px"></div>
            <div class="auth-skel-bar" style="width:68px;height:22px;border-radius:6px"></div>
          </div>
        </div>`;
  return `
    <div class="auth-gate${variant !== 'compact' ? ' tall' : ''}">
      <div class="auth-blur-preview" aria-hidden="true">${preview}</div>
      <div class="auth-gate-overlay">
        <div class="auth-gate-card">
          ${ICON_LOCK}
          <p>${esc(message)}</p>
          <a class="ckpt-link primary" href="${esc(authUrl)}">GitHub 登录</a>
        </div>
      </div>
    </div>`;
}

function isBenchmarkRun(run) {
  return Boolean(run && run.benchmark && Object.keys(run.benchmark).length > 0);
}

function findTrainingRunByExperiment(runs, exp) {
  if (!Array.isArray(runs) || !exp) return null;
  const trainingRuns = runs.filter(r => !isBenchmarkRun(r));
  const exactExp = trainingRuns.find(r => r.experiment === exp);
  if (exactExp) return exactExp;
  return trainingRuns.find(
    r => !r.experiment && !String(r.id || '').startsWith('bench--') && r.id === exp,
  ) || null;
}

async function openCheckpointsForExperiment(openExp) {
  if (!openExp) return null;
  const match = findTrainingRunByExperiment(state.runs, openExp);
  if (match) {
    state.selected = [match.id];
    renderSidebar();
    await fetchSeriesAndRender();
  }
  state.sideTab = 'ckpt';
  await syncSidePanelTabs(true);
  return match;
}

function syncSidePanelTabs(forceCkptReload = false) {
  const cfgBtn = document.getElementById('sideTabCfg');
  const ckptBtn = document.getElementById('sideTabCkpt');
  const refBtn = document.getElementById('ckptRefreshBtn');
  const cfgGrid = document.getElementById('cfgGrid');
  const ckptBody = document.getElementById('ckptSideBody');
  if (!cfgBtn || !ckptBtn || !cfgGrid || !ckptBody) return Promise.resolve();
  const isCkpt = state.sideTab === 'ckpt';
  cfgBtn.classList.toggle('active', !isCkpt);
  ckptBtn.classList.toggle('active', isCkpt);
  cfgGrid.style.display = isCkpt ? 'none' : '';
  ckptBody.style.display = isCkpt ? '' : 'none';
  if (refBtn) refBtn.style.display = isCkpt ? '' : 'none';
  if (isCkpt) return loadSidebarCheckpoints(forceCkptReload);
  return Promise.resolve();
}

let _lastCkptExp = '';
async function loadSidebarCheckpoints(force = false) {
  const bodyEl = document.getElementById('ckptSideBody');
  if (!bodyEl) return;
  const primary = state.runs.find(r => r.id === state.selected[0]);
  if (!primary) {
    bodyEl.innerHTML = '<div class="empty" style="padding:16px">请先选择实验</div>';
    _lastCkptExp = '';
    return;
  }
  if (isBenchmarkRun(primary)) {
    bodyEl.innerHTML = '<div class="empty" style="padding:16px">无可用检查点</div>';
    _lastCkptExp = primary.id;
    return;
  }
  const exp = primary.experiment || primary.id;
  if (!force && _lastCkptExp === exp && bodyEl.childElementCount > 0) return;
  _lastCkptExp = exp;

  const rawDataCard = `
    <div class="ckpt-round">
      <div class="ckpt-group-label">全局指标导出</div>
      <div class="ckpt-files">
        <button type="button" class="ckpt-link primary" id="exportCsvBtn">CSV</button>
        <button type="button" class="ckpt-link" id="exportJsonBtn">JSON</button>
      </div>
    </div>`;
  bodyEl.innerHTML = rawDataCard + '<div id="ckptRemoteBox"><div class="empty" style="padding:12px">加载中…</div></div>';

  const csvBtn = bodyEl.querySelector('#exportCsvBtn');
  if (csvBtn) {
    csvBtn.addEventListener('click', async () => {
      csvBtn.textContent = '导出中…';
      try {
        const s = await fetchFullRunSeries(primary.id).catch(reportExportFailure);
        if (s) downloadTextFile(`${exp}-metrics.csv`, buildRunCsv(s), 'text/csv;charset=utf-8');
      } finally {
        csvBtn.textContent = 'CSV';
      }
    });
  }
  const jsonBtn = bodyEl.querySelector('#exportJsonBtn');
  if (jsonBtn) {
    jsonBtn.addEventListener('click', async () => {
      jsonBtn.textContent = '导出中…';
      try {
        const s = await fetchFullRunSeries(primary.id).catch(reportExportFailure);
        if (s) downloadTextFile(`${exp}-series.json`, JSON.stringify(s), 'application/json;charset=utf-8');
      } finally {
        jsonBtn.textContent = 'JSON';
      }
    });
  }

  const remoteBox = bodyEl.querySelector('#ckptRemoteBox');
  if (!remoteBox) return;
  const listUrl = `/api/checkpoints?exp=${encodeURIComponent(exp)}`;
  try {
    const res = await fetch(listUrl, { redirect: 'manual', credentials: 'same-origin' });
    if (isAuthRequiredResponse(res)) {
      const authUrl = `/api/checkpoint-auth?exp=${encodeURIComponent(exp)}`;
      remoteBox.innerHTML = renderAuthGate({ message: '登录后可下载检查点', authUrl, variant: 'compact' });
      return;
    }
    if (!res.ok) {
      remoteBox.innerHTML = '<div class="empty" style="padding:12px">当前环境暂不支持下载</div>';
      return;
    }
    const data = await res.json();
    const shared = Array.isArray(data.shared_files) ? data.shared_files : [];
    const rounds = Array.isArray(data.rounds) ? data.rounds : [];
    const logs = Array.isArray(data.archived_logs) ? data.archived_logs : [];
    if (!rounds.length && !shared.length && !logs.length) {
      remoteBox.innerHTML = '<div class="empty" style="padding:12px">暂无检查点</div>';
      return;
    }
    const linkOf = (f, primaryStyle) => {
      const href = `/api/checkpoint-file?exp=${encodeURIComponent(exp)}&file=${encodeURIComponent(f.path)}`;
      return `<a class="ckpt-link${primaryStyle ? ' primary' : ''}" href="${esc(href)}" download>${esc(f.name)} <span>(${fmtBytes(f.size)})</span></a>`;
    };
    const requiredCkptFiles = ['checkpoint.json', 'model.pt', 'optimizer.pt'];
    const sharedInfer = shared.filter(f => f.role === 'inference');
    const sharedResume = shared.filter(f => f.role !== 'inference');
    const html = rounds.map(r => {
      const roundFiles = Array.isArray(r.files) ? r.files : [];
      const roundNames = new Set(roundFiles.map(f => f.name));
      const hasAllThree = requiredCkptFiles.every(name => roundNames.has(name));
      const isComplete = typeof r.complete === 'boolean' ? (r.complete && hasAllThree) : hasAllThree;
      const missingFiles = Array.isArray(r.missing_files) && r.missing_files.length
        ? r.missing_files
        : requiredCkptFiles.filter(name => !roundNames.has(name));
      const inferFiles = roundFiles.filter(f => f.role === 'inference').concat(sharedInfer);
      const resumeFiles = roundFiles.filter(f => f.role !== 'inference').concat(sharedResume);
      const resumeSection = isComplete
        ? (resumeFiles.length ? `<div class="ckpt-group-label">完整检查点</div><div class="ckpt-files">${resumeFiles.map(f => linkOf(f, false)).join('')}</div>` : '')
        : `<div class="ckpt-group-label">不完整检查点</div><div class="ckpt-files"><span class="status-pill">缺件：${esc(missingFiles.join('、'))}</span></div>`;
      return `
        <div class="ckpt-round">
          <strong>R${esc(r.round)}</strong>${isComplete ? '' : ' <span class="status-pill">不完整</span>'}
          <div class="ckpt-group-label">推理权重</div>
          <div class="ckpt-files">${inferFiles.map(f => linkOf(f, true)).join('') || '<span class="status-pill">—</span>'}</div>
          ${resumeSection}
        </div>`;
    }).join('');
    const logsHtml = logs.length ? `
      <div class="ckpt-round">
        <div class="ckpt-group-label">训练日志</div>
        <div class="ckpt-files">${logs.map(l => linkOf({ name: l.name, path: l.path, size: l.size }, false)).join('')}</div>
      </div>` : '';
    remoteBox.innerHTML = html + logsHtml;
  } catch (err) {
    remoteBox.innerHTML = '<div class="empty" style="padding:12px">加载失败</div>';
  }
}

function renderChangelogTab() {
  const wrap = document.getElementById('changelogPanelWrap');
  if (!state.selected.length) {
    wrap.innerHTML = '<div class="empty">请先选择实验</div>';
    return;
  }
  const anyLocked = state.selected.some(id => state.seriesByRun[id]?.adjustments_locked === true);
  if (anyLocked) {
    wrap.innerHTML = renderAuthGate({
      message: '登录后可查看调整记录',
      authUrl: '/api/checkpoint-auth?tab=changelog',
      variant: 'changelog',
    });
    return;
  }
  const sections = [];
  for (const runId of state.selected) {
    const run = state.runs.find(r => r.id === runId);
    const data = state.seriesByRun[runId];
    const runName = run ? run.name : runId;
    const swatch = runColor(runId);
    const rawAdj = (data && Array.isArray(data.adjustments)) ? data.adjustments : [];
    const latestRound = run?.latest_round ?? (data?.round_steps?.length ? data.round_steps[data.round_steps.length - 1] : 0);

    const entries = rawAdj.length
      ? rawAdj
      : (data?.config && Object.keys(data.config).length ? [{
          round: 0,
          optimizer_updates: null,
          timestamp: null,
          mode: 'train',
          note: null,
          changes: [],
          config: data.config,
        }] : []);

    if (!entries.length) {
      sections.push(`
        <div class="changelog-run">
          <div class="changelog-run-head">
            <div class="changelog-run-title"><span class="run-swatch" style="background:${swatch}"></span>${esc(runName)}</div>
          </div>
          <div class="empty">暂无调整记录</div>
        </div>
      `);
      continue;
    }

    let totalChanges = 0;
    const cardsHtml = entries.map((entry, idx) => {
      const startR = typeof entry.round === 'number' ? entry.round : 0;
      const nextEntry = entries[idx + 1];
      const endLabel = nextEntry && typeof nextEntry.round === 'number'
        ? `R${nextEntry.round}`
        : (latestRound >= startR ? `R${latestRound}` : '当前');
      const changes = Array.isArray(entry.changes) ? entry.changes : [];
      totalChanges += changes.length;
      const hasChanges = changes.length > 0;
      const isStart = idx === 0 && entry.mode !== 'resume' && startR === 0;
      const cardKind = isStart ? 'kind-start' : (hasChanges ? 'kind-adjust' : '');
      const chipKind = isStart ? 'start' : (hasChanges ? 'adjust' : 'resume');
      const chipText = isStart
        ? '首次启动'
        : (hasChanges ? `调整 ${changes.length} 项` : '续训');
      const metaParts = [];
      if (typeof entry.optimizer_updates === 'number') metaParts.push(`优化步 ${entry.optimizer_updates}`);
      if (entry.commit) metaParts.push(`commit ${String(entry.commit).slice(0, 8)}`);
      if (entry.timestamp) metaParts.push(formatIsoTime(entry.timestamp));
      if (entry.run_id) metaParts.push(entry.run_id);

      const noteHtml = entry.note
        ? `<div class="changelog-note">${esc(entry.note)}</div>`
        : '';

      const diffHtml = hasChanges
        ? `<table class="changelog-diff-table">
            <thead><tr><th style="width:34%">参数</th><th style="width:33%">原值</th><th style="width:33%">新值</th></tr></thead>
            <tbody>
              ${changes.map(ch => `<tr>
                <td>${esc(CONFIG_LABELS[ch.key] || ch.key)}</td>
                <td class="diff-old">${esc(formatConfigValue(ch.before))}</td>
                <td class="diff-new">${esc(formatConfigValue(ch.after))}</td>
              </tr>`).join('')}
            </tbody>
          </table>`
        : '';

      const cfgObj = (entry.config && typeof entry.config === 'object') ? entry.config : {};
      const snapKeys = Object.keys(cfgObj).filter(k => !CONFIG_HIDDEN.has(k)).sort();
      let snapBodyHtml = '';
      if (snapKeys.length) {
        const keyToGroup = buildConfigKeyToGroupMap();
        const { groups: activeSnapGroups, useHeaders } = groupConfigItems(snapKeys, k => keyToGroup.get(k));
        const renderSnapRow = k => {
          const label = CONFIG_LABELS[k] || k;
          const val = formatConfigValue(cfgObj[k]);
          return `<div class="changelog-snap-row"><span>${esc(label)}</span><strong title="${esc(val)}">${esc(val)}</strong></div>`;
        };
        if (useHeaders) {
          snapBodyHtml = activeSnapGroups.map(g => (
            `<div class="changelog-snap-group">${esc(g.label)}</div>`
            + g.items.map(renderSnapRow).join('')
          )).join('');
        } else {
          snapBodyHtml = snapKeys.map(renderSnapRow).join('');
        }
      }
      const snapHtml = snapKeys.length
        ? `<details class="changelog-snap"${isStart && entries.length === 1 ? ' open' : ''}>
            <summary>参数快照 (${snapKeys.length})</summary>
            <div class="changelog-snap-grid">
              ${snapBodyHtml}
            </div>
          </details>`
        : '';

      return {
        order: idx,
        html: `
          <div class="changelog-card ${cardKind}">
            <div class="changelog-card-head">
              <div class="changelog-head-left">
                <span class="changelog-range">R${startR} → ${esc(endLabel)}</span>
                <span class="changelog-chip ${chipKind}">${esc(chipText)}</span>
              </div>
              <div class="changelog-meta">${metaParts.map(p => `<span>${esc(p)}</span>`).join('')}</div>
            </div>
            ${noteHtml}
            ${diffHtml}
            ${snapHtml}
          </div>
        `,
      };
    }).reverse().map(x => x.html).join('');

    const stageSummary = totalChanges > 0
      ? `${entries.length} 个阶段 · ${totalChanges} 项变更`
      : `${entries.length} 个阶段`;
    sections.push(`
      <div class="changelog-run">
        <div class="changelog-run-head">
          <div class="changelog-run-title"><span class="run-swatch" style="background:${swatch}"></span>${esc(runName)}</div>
          <span class="status-pill">${esc(stageSummary)}</span>
        </div>
        <div class="changelog-timeline">${cardsHtml}</div>
      </div>
    `);
  }
  wrap.innerHTML = `<div class="changelog-panel">${sections.join('')}</div>`;
}
