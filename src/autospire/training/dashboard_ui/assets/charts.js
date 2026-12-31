function buildChartSeries(spec, seriesSource = state.seriesByRun, runIds = state.selected) {
  const series = [];
  const multiRun = runIds.length > 1;
  for (const runId of runIds) {
    const data = seriesSource[runId];
    if (!data) continue;
    const baseColor = runColor(runId);
    if (spec.kind === 'credit') {
      const buckets = Array.isArray(spec.buckets) && spec.buckets.length ? spec.buckets : ['combat', 'between_combat'];
      const phases = PHASE_LABELS[spec.tab] || PHASE_LABELS.default || {};
      for (const bucket of buckets) {
        const ys = data.round_metrics?.[spec.kind + '/' + bucket + '/' + spec.field];
        if (!ys || !ys.some(Number.isFinite)) continue;
        const name = phases[bucket] ?? bucket;
        series.push({
          label: multiRun ? name + ' · ' + runId : name,
          xs: data.round_steps,
          ys,
          points: true,
          color: RUN_COLORS[series.length % RUN_COLORS.length],
        });
      }
    } else if (spec.kind === 'eval_stack' || spec.kind === 'round_stack') {
      // Stacked outcome histogram displays the 100% composition for the primary selected run.
      if (runId !== runIds[0]) continue;
      const isEval = spec.kind === 'eval_stack';
      const xs = isEval ? (data.eval_steps || []) : (data.round_steps || []);
      if (!xs.length) continue;
      const metricBag = isEval ? (data.eval_metrics || {}) : (data.round_metrics || {});
      const items = Array.isArray(spec.stack_items) ? spec.stack_items : [];
      const hasDirect = items.length > 0 && items.some(it => Array.isArray(metricBag[it.key]) && metricBag[it.key].some(Number.isFinite));
      if (hasDirect) {
        for (const it of items) {
          const ys = metricBag[it.key];
          if (!Array.isArray(ys)) continue;
          series.push({
            label: multiRun ? `${it.label} · ${runId}` : it.label,
            xs,
            ys,
            color: it.color || baseColor,
            stack: 'outcome',
          });
        }
      }
    } else if (spec.kind === 'round') {
      const ys = data.round_metrics?.[spec.key];
      if (!ys || !ys.some(v => v !== null)) continue;
      series.push({ label: multiRun ? runId : spec.title, xs: data.round_steps, ys, color: baseColor });
    } else if (spec.kind === 'eval') {
      const ys = data.eval_metrics?.[spec.key];
      if (!ys || !ys.some(v => v !== null)) continue;
      series.push({ label: multiRun ? runId : spec.title, xs: data.eval_steps, ys, color: baseColor, points: true });
    } else if (spec.kind === 'train_char' || spec.kind === 'eval_char') {
      const isEval = spec.kind === 'eval_char';
      const bag = isEval ? (data.eval_chars || {}) : (data.train_chars?.[spec.field] || {});
      for (const ch of sortedChars(bag)) {
        const ys = isEval ? bag[ch]?.[spec.field] : bag[ch];
        if (!ys || !ys.some(v => v !== null)) continue;
        series.push({
          label: multiRun ? `${ch} · ${runId}` : ch,
          xs: isEval ? bag[ch].steps : data.round_steps,
          ys,
          color: multiRun ? baseColor : (Object.hasOwn(CHAR_COLORS, ch) ? CHAR_COLORS[ch] : baseColor),
          ...(isEval ? { points: true } : {}),
        });
      }
    }
  }
  return series;
}

function disposeCharts() {
  if (_zoomRaf) {
    if (typeof cancelAnimationFrame === 'function') cancelAnimationFrame(_zoomRaf);
    _zoomRaf = 0;
  }
  if (_zoomSyncOffscreenTimer) {
    clearTimeout(_zoomSyncOffscreenTimer);
    _zoomSyncOffscreenTimer = 0;
  }
  _pendingZoom = null;
  for (const entry of state.charts.values()) {
    try { entry.chart.dispose(); } catch (_) {}
    if (entry.card && entry.card.parentNode) entry.card.parentNode.removeChild(entry.card);
  }
  state.charts.clear();
  state.connectedChartIds = '';
}

function getChartAdjustmentMarks(primarySeries) {
  if (!primarySeries || !Array.isArray(primarySeries.adjustments) || state.selected.length !== 1) {
    return [];
  }
  return primarySeries.adjustments
    .filter(a => typeof a.round === 'number' && Number.isFinite(a.round) && a.round > 0 && ((Array.isArray(a.changes) && a.changes.length > 0) || a.note))
    .map(a => ({ round: a.round, note: typeof a.note === 'string' ? a.note : '' }));
}

function computeChartDataSig(spec, series, theme, isMobile, widthBucket = 0) {
  const primarySeries = state.seriesByRun[state.selected[0]];
  const adjMarks = getChartAdjustmentMarks(primarySeries);
  const parts = [
    JSON.stringify([
      spec.id,
      spec.kind || '',
      spec.title || '',
      spec.fmt || '',
      spec.smoothable === false ? 0 : 1,
      spec.y_min ?? null,
      spec.y_bounds || null,
      theme,
      isMobile ? 1 : 0,
      widthBucket,
      state.smoothing,
      state.rawTraceMax,
      state.xScale,
      state.yScale,
      state.selected,
      adjMarks,
    ]),
  ];
  for (const s of series) {
    const xs = Array.isArray(s.xs) ? s.xs : [];
    const ys = Array.isArray(s.ys) ? s.ys : [];
    const xOut = new Array(xs.length);
    for (let i = 0; i < xs.length; i++) {
      const x = xs[i];
      xOut[i] = typeof x === 'number' && Number.isFinite(x) ? String(x) : '!';
    }
    const yOut = new Array(ys.length);
    for (let i = 0; i < ys.length; i++) {
      const y = ys[i];
      yOut[i] = typeof y === 'number' && Number.isFinite(y) ? String(y) : '';
    }
    parts.push(
      JSON.stringify([s.label ?? '', s.color ?? '', s.points ? 1 : 0, xs.length, ys.length]),
      xOut.join(','),
      yOut.join(','),
    );
  }
  return parts.join('\x1f');
}

function estimateLegendRows(names, availableWidth) {
  if (!names || names.length <= 1) return 0;
  const maxW = Math.max(120, availableWidth || 300);
  let rows = 1;
  let curW = 0;
  for (const name of names) {
    let textW = 0;
    for (const ch of String(name)) {
      textW += ch.charCodeAt(0) > 127 ? 11.5 : 6.6;
    }
    const itemW = 12 + 5 + textW + 10;
    if (curW > 0 && curW + itemW > maxW) {
      rows++;
      curW = itemW;
    } else {
      curW += itemW;
    }
  }
  return rows;
}

function makeLineSeries(name, data, color, opts) {
  return { name, type: 'line', data, animation: false, itemStyle: { color }, ...opts };
}

function computeZoomWindow(cur, factor, anchorFrac = 0.5, minSpan = 1) {
  const start = cur ? cur.start : 0;
  const end = cur ? cur.end : 100;
  const span = Math.max(minSpan, end - start);
  const nextSpan = Math.max(minSpan, Math.min(100, span * factor));
  const anchor = Math.max(0, Math.min(1, anchorFrac));
  const center = start + span * anchor;
  let nextStart = center - nextSpan * anchor;
  let nextEnd = nextStart + nextSpan;
  if (nextStart < 0) { nextEnd -= nextStart; nextStart = 0; }
  if (nextEnd > 100) { nextStart -= (nextEnd - 100); nextEnd = 100; }
  nextStart = Math.max(0, nextStart);
  nextEnd = Math.min(100, nextEnd);
  if (factor >= 1 && nextStart <= 0.25 && nextEnd >= 99.75) return null;
  if (nextEnd - nextStart >= 99.999) return null;
  return { start: nextStart, end: nextEnd };
}

function computePanWindow(cur, deltaFrac) {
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

function makeEChartOption(spec, series, { includeDataZoom = true, legendSelected = null, containerWidth = 0, yZoomRange = null } = {}) {
  const isMobile = window.matchMedia('(max-width: 900px)').matches;
  const [textCol, mutedCol, gridCol, borderCol, tipBg, accentCol] =
    ['--text', '--muted', '--grid', '--border', '--tooltip-bg', '--accent'].map(resolveCssColor);

  if (spec.kind === 'eval_stack' || spec.kind === 'round_stack') {
    const baseXs = series.length && Array.isArray(series[0].xs) ? series[0].xs : [];
    const maxBars = isMobile ? 60 : 140;
    let barIdx;
    if (baseXs.length <= maxBars) {
      barIdx = baseXs.map((_, i) => i);
    } else {
      barIdx = [];
      const stride = (baseXs.length - 1) / (maxBars - 1);
      let prev = -1;
      for (let k = 0; k < maxBars; k++) {
        const idx = k === maxBars - 1 ? baseXs.length - 1 : Math.round(k * stride);
        if (idx !== prev) { barIdx.push(idx); prev = idx; }
      }
    }
    const categories = barIdx.map(i => 'R' + baseXs[i]);
    const legendNames = [];
    const ecSeries = [];
    for (const s of series) {
      const color = resolveCssColor(s.color);
      legendNames.push(s.label);
      ecSeries.push({
        name: s.label,
        type: 'bar',
        stack: s.stack || 'outcome',
        animation: false,
        barMaxWidth: 26,
        itemStyle: { color },
        emphasis: { focus: 'series' },
        data: barIdx.map(i => {
          const v = s.ys[i];
          return v != null && Number.isFinite(v) ? v : null;
        }),
      });
    }
    const showLegend = legendNames.length > 1;
    const availW = Math.max(120, (containerWidth || (isMobile ? 340 : 480)) - 92);
    const legendRows = showLegend ? estimateLegendRows(legendNames, availW) : 0;
    return {
      backgroundColor: 'transparent',
      animation: false,
      tooltip: {
        trigger: 'axis',
        axisPointer: { type: 'shadow' },
        backgroundColor: tipBg,
        borderColor: borderCol,
        borderWidth: 1,
        padding: [8, 10],
        extraCssText: 'border-radius:8px;box-shadow:0 8px 24px rgba(0,0,0,0.28);',
        textStyle: { color: textCol, fontSize: 11.5 },
        formatter: (params) => {
          if (!Array.isArray(params) || !params.length) return '';
          const lines = [`<div style="font-weight:700;margin-bottom:4px">${esc(params[0].axisValue)}</div>`];
          for (const p of params) {
            const v = Array.isArray(p.value) ? p.value[1] : p.value;
            lines.push(`<div style="display:flex;justify-content:space-between;gap:14px"><span>${p.marker}${esc(p.seriesName)}</span><strong style="font-variant-numeric:tabular-nums">${fmtVal(v, spec.fmt || 'pct')}</strong></div>`);
          }
          return lines.join('');
        },
      },
      legend: showLegend ? {
        show: true, type: 'plain', top: 0, left: 0, width: availW, itemWidth: 10, itemHeight: 8, itemGap: 8,
        textStyle: { color: mutedCol, fontSize: 11 }, data: legendNames,
        ...(legendSelected ? { selected: legendSelected } : {}),
      } : { show: false },
      toolbox: {
        right: 2, top: -4, itemSize: 12,
        iconStyle: { borderColor: mutedCol, opacity: 0.65 },
        emphasis: { iconStyle: { borderColor: accentCol || textCol, opacity: 1 } },
        feature: {
          myExportData: {
            show: true,
            title: '导出指标 CSV',
            icon: 'path://M4 4h16v16H4z M4 10h16 M10 4v16',
            onclick: () => exportSingleChartCsv(spec).catch(reportExportFailure),
          },
          mySaveImage: {
            show: true,
            title: '导出图片',
            icon: 'path://M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4 M7 10l5 5 5-5 M12 15V3',
            onclick: () => exportSingleChart(spec),
          },
        },
      },
      grid: { left: 56, right: 16, top: showLegend ? (legendRows * 20 + 14) : 20, bottom: 24 },
      xAxis: {
        type: 'category',
        data: categories,
        axisLine: { lineStyle: { color: borderCol } },
        axisLabel: { color: mutedCol, fontSize: 10 },
        splitLine: { show: false },
      },
      yAxis: {
        type: 'value',
        min: 0,
        max: 1,
        axisLine: { show: false },
        axisTick: { show: false },
        axisLabel: { color: mutedCol, fontSize: 10, formatter: v => Math.round(v * 100) + '%' },
        splitLine: { lineStyle: { color: gridCol } },
      },
      ...(includeDataZoom ? {
        dataZoom: [
          {
            id: 'dzX',
            type: 'inside',
            xAxisIndex: 0,
            filterMode: 'none',
            zoomOnMouseWheel: false,
            moveOnMouseMove: false,
            moveOnMouseWheel: false,
            start: state.zoomRange ? state.zoomRange.start : 0,
            end: state.zoomRange ? state.zoomRange.end : 100,
          },
        ],
      } : {}),
      series: ecSeries,
    };
  }

  const targetPoints = isMobile ? 280 : 720;
  const alpha = spec.smoothable === false ? 0 : state.smoothing;
  const showRaw = alpha > 0 && (state.rawTraceMax >= 9 || series.length <= state.rawTraceMax);

  const ecSeries = [];
  const legendNames = [];
  const wantXLog = state.xScale === 'log';
  const wantYLog = state.yScale === 'log';
  let hasPosX = false;
  let hasPosY = false;
  const prepared = [];

  for (let sIdx = 0; sIdx < series.length; sIdx++) {
    const s = series[sIdx];
    const fullSm = alpha > 0 ? ema(s.ys, alpha) : s.ys;
    const indices = lttbIndices(s.xs, fullSm, targetPoints);
    for (let k = 0; k < indices.length; k++) {
      const i = indices[k];
      const x = s.xs[i];
      const yVal = alpha > 0 ? fullSm[i] : s.ys[i];
      if (Number.isFinite(x) && x > 0) hasPosX = true;
      if (yVal != null && Number.isFinite(yVal) && yVal > 0) hasPosY = true;
    }
    prepared.push({ s, fullSm, indices });
  }
  const useXLog = wantXLog && hasPosX;
  const useYLog = wantYLog && hasPosY;

  const primarySeries = state.seriesByRun[state.selected[0]];
  const adjMarks = getChartAdjustmentMarks(primarySeries).map(a => ({
    xAxis: a.round,
    name: a.note ? `R${a.round}: ${a.note}` : `R${a.round} 调整`,
    label: { formatter: `R${a.round}`, color: mutedCol, fontSize: 10, position: 'insideEndTop' },
  }));

  const sanitizeY = (v) => (v != null && Number.isFinite(v) && (!useYLog || v > 0) ? v : null);

  for (let sIdx = 0; sIdx < prepared.length; sIdx++) {
    const { s, fullSm, indices } = prepared[sIdx];
    const color = resolveCssColor(s.color);
    const smoothPairs = [], rawPairs = [];
    let validCount = 0, hasIsolatedPoint = false;
    for (let k = 0; k < indices.length; k++) {
      const i = indices[k], x = s.xs[i];
      if (useXLog && (!Number.isFinite(x) || x <= 0)) continue;
      const rawY = sanitizeY(s.ys[i]);
      const smY = sanitizeY(fullSm[i]);
      const plottedY = alpha > 0 ? smY : rawY;
      if (plottedY != null) {
        validCount++;
        const prevY = k > 0 ? sanitizeY(alpha > 0 ? fullSm[indices[k - 1]] : s.ys[indices[k - 1]]) : null;
        const nextY = k < indices.length - 1 ? sanitizeY(alpha > 0 ? fullSm[indices[k + 1]] : s.ys[indices[k + 1]]) : null;
        if (prevY == null && nextY == null) hasIsolatedPoint = true;
      }
      rawPairs.push([x, rawY]);
      smoothPairs.push([x, smY]);
    }
    const sparse = validCount <= 40;
    if (showRaw) {
      ecSeries.push(makeLineSeries(s.label + ' (原始)', rawPairs, color, {
        showSymbol: false, silent: true, lineStyle: { width: 1, color, opacity: 0.2 }, tooltip: { show: false },
      }));
    }
    legendNames.push(s.label);
    ecSeries.push(makeLineSeries(s.label, alpha > 0 ? smoothPairs : rawPairs, color, {
      showSymbol: (Boolean(s.points) && sparse) || validCount === 1 || (hasIsolatedPoint && sparse),
      symbolSize: sparse ? 5 : 4,
      lineStyle: { width: 1.9, color },
      emphasis: { focus: series.length > 1 ? 'series' : 'none', lineStyle: { width: 2.5, color } },
      ...(sIdx === 0 && adjMarks.length ? {
        markLine: {
          silent: true,
          symbol: 'none',
          lineStyle: { color: mutedCol, type: 'dashed', width: 1, opacity: 0.5 },
          data: adjMarks,
        },
      } : {}),
    }));
  }

  const showLegend = legendNames.length > 1;
  const availW = Math.max(120, (containerWidth || (isMobile ? 340 : 480)) - 92);
  const legendRows = showLegend ? estimateLegendRows(legendNames, availW) : 0;

  return {
    backgroundColor: 'transparent',
    animation: false,
    tooltip: {
      trigger: 'axis',
      backgroundColor: tipBg,
      borderColor: borderCol,
      borderWidth: 1,
      padding: [8, 10],
      extraCssText: 'border-radius:8px;box-shadow:0 8px 24px rgba(0,0,0,0.28);',
      textStyle: { color: textCol, fontSize: 11.5 },
      axisPointer: { type: 'cross', lineStyle: { color: mutedCol, type: 'dashed' }, crossStyle: { color: mutedCol } },
      formatter: (params) => {
        if (!Array.isArray(params) || !params.length) return '';
        const lines = [`<div style="font-weight:700;margin-bottom:4px">R${esc(params[0].axisValue)}</div>`];
        for (const p of params) {
          if (String(p.seriesName).endsWith(' (原始)')) continue;
          const v = Array.isArray(p.value) ? p.value[1] : p.value;
          lines.push(`<div style="display:flex;justify-content:space-between;gap:14px"><span>${p.marker}${esc(p.seriesName)}</span><strong style="font-variant-numeric:tabular-nums">${fmtVal(v, spec.fmt)}</strong></div>`);
        }
        return lines.join('');
      },
    },
    legend: showLegend ? {
      show: true, type: 'plain', top: 0, left: 0, width: availW, itemWidth: 10, itemHeight: 6, itemGap: 8,
      textStyle: { color: mutedCol, fontSize: 11 }, data: legendNames,
      ...(legendSelected ? { selected: legendSelected } : {}),
    } : { show: false },
    toolbox: {
      right: 2, top: -4, itemSize: 12,
      iconStyle: { borderColor: mutedCol, opacity: 0.65 },
      emphasis: { iconStyle: { borderColor: accentCol || textCol, opacity: 1 } },
      feature: {
        dataZoom: { xAxisIndex: 0, yAxisIndex: 0, title: { zoom: '框选双轴缩放', back: '还原缩放' } },
        myExportData: {
          show: true,
          title: '导出指标 CSV',
          icon: 'path://M4 4h16v16H4z M4 10h16 M10 4v16',
          onclick: () => exportSingleChartCsv(spec).catch(reportExportFailure),
        },
        mySaveImage: {
          show: true,
          title: '导出图片',
          icon: 'path://M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4 M7 10l5 5 5-5 M12 15V3',
          onclick: () => exportSingleChart(spec),
        },
      },
    },
    grid: { left: 56, right: 16, top: showLegend ? (legendRows * 20 + 14) : 20, bottom: 24 },
    xAxis: useXLog ? {
      type: 'log', logBase: 10, min: 'dataMin', max: 'dataMax',
      axisLine: { lineStyle: { color: borderCol } },
      axisLabel: { color: mutedCol, fontSize: 10, formatter: v => 'R' + (v >= 1 ? Math.round(v) : Number(v.toPrecision(2))) },
      axisPointer: { label: { formatter: p => 'R' + Math.round(p.value) } },
      splitLine: { lineStyle: { color: gridCol } },
    } : {
      type: 'value', min: 'dataMin', max: 'dataMax',
      axisLine: { lineStyle: { color: borderCol } },
      axisLabel: { color: mutedCol, fontSize: 10, formatter: v => 'R' + Math.round(v) },
      axisPointer: { label: { formatter: p => 'R' + Math.round(p.value) } },
      splitLine: { lineStyle: { color: gridCol } },
    },
    yAxis: buildYAxis(spec, mutedCol, gridCol, { log: useYLog }),
    ...(includeDataZoom ? {
      dataZoom: [
        {
          id: 'dzX',
          type: 'inside',
          xAxisIndex: 0,
          filterMode: 'none',
          zoomOnMouseWheel: false,
          moveOnMouseMove: false,
          moveOnMouseWheel: false,
          start: state.zoomRange ? state.zoomRange.start : 0,
          end: state.zoomRange ? state.zoomRange.end : 100,
        },
        {
          id: 'dzY_' + spec.id,
          type: 'inside',
          yAxisIndex: 0,
          filterMode: 'none',
          zoomOnMouseWheel: false,
          moveOnMouseMove: false,
          moveOnMouseWheel: false,
          start: yZoomRange ? yZoomRange.start : 0,
          end: yZoomRange ? yZoomRange.end : 100,
        },
      ],
    } : {}),
    series: ecSeries,
  };
}

function buildYAxis(spec, mutedCol, gridCol, { log = false } = {}) {
  if (log) {
    return {
      type: 'log',
      logBase: 10,
      scale: true,
      min: (v) => (Number.isFinite(v.min) && v.min > 0 ? v.min * 0.85 : undefined),
      max: (v) => (Number.isFinite(v.max) && v.max > 0 ? v.max * 1.15 : undefined),
      axisLine: { show: false },
      axisLabel: { color: mutedCol, fontSize: 10, formatter: v => fmtVal(v, spec.fmt) },
      axisPointer: { label: { formatter: p => fmtVal(p.value, spec.fmt) } },
      splitLine: { lineStyle: { color: gridCol } },
    };
  }
  const bounds = Array.isArray(spec.y_bounds) && spec.y_bounds.length === 2
    ? spec.y_bounds
    : (spec.fmt === 'pct' ? [0, 1] : null);
  const hardMin = typeof spec.y_min === 'number' ? spec.y_min : null;
  const hardMax = typeof spec.y_max === 'number' ? spec.y_max : null;
  const clampLo = (padded, dataMin) => {
    let r = padded;
    if (bounds != null && dataMin >= bounds[0] && r < bounds[0]) r = bounds[0];
    if (hardMin != null && dataMin >= hardMin && r < hardMin) r = hardMin;
    return Math.min(r, dataMin);
  };
  const clampHi = (padded, dataMax) => {
    let r = padded;
    if (bounds != null && dataMax <= bounds[1] && r > bounds[1]) r = bounds[1];
    if (hardMax != null && dataMax <= hardMax && r > hardMax) r = hardMax;
    return Math.max(r, dataMax);
  };
  return {
    type: 'value',
    scale: true,
    min: (v) => {
      if (!Number.isFinite(v.min) || !Number.isFinite(v.max)) return hardMin ?? (bounds ? bounds[0] : 0);
      const span = v.max - v.min;
      if (span <= 1e-12) {
        if (hardMin != null && v.min >= hardMin) return hardMin;
        if (v.min === 0) return clampLo(0, 0);
        const pad = Math.max(Math.abs(v.min) * 0.15, 1e-6);
        return clampLo(v.min - pad, v.min);
      }
      return clampLo(v.min - span * 0.1, v.min);
    },
    max: (v) => {
      if (!Number.isFinite(v.min) || !Number.isFinite(v.max)) return hardMax ?? (bounds ? bounds[1] : 1);
      const span = v.max - v.min;
      if (span <= 1e-12) {
        if (v.max === 0) return clampHi(bounds ? Math.min(bounds[1], 0.1) : 1, 0);
        if (hardMin === 0 && v.max > 0) return clampHi(v.max * 1.25, v.max);
        const pad = Math.max(Math.abs(v.max) * 0.15, 1e-6);
        return clampHi(v.max + pad, v.max);
      }
      return clampHi(v.max + span * 0.1, v.max);
    },
    axisLine: { show: false },
    ...(spec.fmt === 'int' ? { minInterval: 1 } : {}),
    axisLabel: { color: mutedCol, fontSize: 10, formatter: v => fmtVal(v, spec.fmt) },
    axisPointer: { label: { formatter: p => fmtVal(p.value, spec.fmt) } },
    splitLine: { lineStyle: { color: gridCol } },
  };
}

function applyGridLayout(doResize = true) {
  const grid = document.getElementById('chartsGrid');
  const normCols = normalizeCols(state.cols);
  state.cols = normCols;
  const targets = [grid];
  if (grid && typeof grid.querySelectorAll === 'function') {
    for (const sub of grid.querySelectorAll('.chart-group-grid')) targets.push(sub);
  }
  const fixed = normCols !== 'auto';
  for (const el of targets) {
    if (!el || !el.classList) continue;
    el.classList.toggle('cols-fixed', fixed);
  }
  if (fixed) document.documentElement.style.setProperty('--grid-cols', normCols);
  else if (typeof document.documentElement.style.removeProperty === 'function') {
    document.documentElement.style.removeProperty('--grid-cols');
  }
  document.documentElement.style.setProperty('--chart-h', state.chartHeight + 'px');
  if (doResize) {
    for (const inst of getChartInstances()) inst.resize();
  }
}

function applyChartUpdate(entry, update) {
  entry.chart.setOption(update.option, { notMerge: false, replaceMerge: ['series', 'legend', 'xAxis', 'yAxis'] });
  entry.dataSig = update.dataSig;
  entry.theme = update.theme;
  entry.gridTop = update.option.grid?.top || 24;
  if (entry.isPointerInside && entry.lastPointer) {
    entry.chart.dispatchAction({ type: 'showTip', x: entry.lastPointer.x, y: entry.lastPointer.y });
  }
}

let _syncingZoom = false;
let _zoomRaf = 0;
let _zoomSyncOffscreenTimer = 0;
let _pendingZoom = null;

function hasAnyZoom() {
  if (state.zoomRange) return true;
  for (const entry of state.charts.values()) {
    if (entry.yZoomRange) return true;
  }
  return false;
}

function syncChartZoomCursor(entry) {
  if (!entry || !entry.box) return;
  const zoomed = !entry.boxZoomActive && (Boolean(state.zoomRange) || Boolean(entry.yZoomRange));
  entry.box.classList.toggle('zoomed', zoomed);
}

function syncResetZoomBtn() {
  const btn = document.getElementById('resetZoomBtn');
  if (!btn) return;
  const inChartTab = state.tab !== 'model' && state.tab !== 'changelog';
  btn.style.display = (inChartTab && hasAnyZoom()) ? 'inline-flex' : 'none';
  for (const entry of state.charts.values()) syncChartZoomCursor(entry);
}

function isChartVisible(entry) {
  if (!entry || !entry.box || typeof entry.box.getBoundingClientRect !== 'function') return true;
  const rect = entry.box.getBoundingClientRect();
  const vh = typeof window !== 'undefined' && window.innerHeight ? window.innerHeight : 1200;
  return rect.bottom >= -120 && rect.top <= vh + 120;
}

function dispatchSilentZoom(chart, batch) {
  if (!chart || !batch.length) return;
  const payload = batch.length === 1
    ? { type: 'dataZoom', ...batch[0], escapeConnect: true }
    : { type: 'dataZoom', batch, escapeConnect: true };
  chart.dispatchAction(payload, { silent: true });
}

function flushAxisZoom(entry, syncX, syncY, { visibleOnly = false } = {}) {
  _syncingZoom = true;
  try {
    const sx = state.zoomRange ? state.zoomRange.start : 0;
    const ex = state.zoomRange ? state.zoomRange.end : 100;
    if (entry && (syncX || syncY)) {
      const batch = [];
      if (syncX) batch.push({ dataZoomId: 'dzX', start: sx, end: ex });
      if (syncY) {
        const sy = entry.yZoomRange ? entry.yZoomRange.start : 0;
        const ey = entry.yZoomRange ? entry.yZoomRange.end : 100;
        batch.push({ dataZoomId: 'dzY_' + entry.spec.id, start: sy, end: ey });
      }
      dispatchSilentZoom(entry.chart, batch);
    }
    if (syncX) {
      for (const item of state.charts.values()) {
        if (item === entry) continue;
        if (visibleOnly && !isChartVisible(item)) continue;
        dispatchSilentZoom(item.chart, [{ dataZoomId: 'dzX', start: sx, end: ex }]);
      }
    }
  } finally {
    _syncingZoom = false;
  }
  syncResetZoomBtn();
}

function scheduleAxisZoom(entry, nextX, nextY) {
  const hasX = nextX !== undefined;
  const hasY = nextY !== undefined && Boolean(entry);
  if (hasX) state.zoomRange = nextX;
  if (hasY) entry.yZoomRange = nextY;
  if (!_pendingZoom) {
    _pendingZoom = { entry, syncX: hasX, syncY: hasY };
  } else {
    _pendingZoom.entry = entry || _pendingZoom.entry;
    _pendingZoom.syncX = _pendingZoom.syncX || hasX;
    _pendingZoom.syncY = _pendingZoom.syncY || hasY;
  }
  if (!_zoomRaf) {
    _zoomRaf = requestAnimationFrame(() => {
      _zoomRaf = 0;
      const pending = _pendingZoom;
      _pendingZoom = null;
      if (!pending) return;
      flushAxisZoom(pending.entry, pending.syncX, pending.syncY, { visibleOnly: state.charts.size > 6 });
      if (pending.syncX && state.charts.size > 6) {
        if (_zoomSyncOffscreenTimer) clearTimeout(_zoomSyncOffscreenTimer);
        _zoomSyncOffscreenTimer = setTimeout(() => {
          _zoomSyncOffscreenTimer = 0;
          flushAxisZoom(null, true, false, { visibleOnly: false });
        }, 80);
      }
    });
  }
}

function resetAllZoom() {
  if (_zoomRaf) {
    if (typeof cancelAnimationFrame === 'function') cancelAnimationFrame(_zoomRaf);
    _zoomRaf = 0;
  }
  if (_zoomSyncOffscreenTimer) {
    clearTimeout(_zoomSyncOffscreenTimer);
    _zoomSyncOffscreenTimer = 0;
  }
  _pendingZoom = null;
  _syncingZoom = true;
  try {
    state.zoomRange = null;
    for (const entry of state.charts.values()) {
      entry.yZoomRange = null;
      entry.box?.classList.remove('panning');
      dispatchSilentZoom(entry.chart, [
        { dataZoomId: 'dzX', start: 0, end: 100 },
        { dataZoomId: 'dzY_' + entry.spec.id, start: 0, end: 100 },
      ]);
    }
  } finally {
    _syncingZoom = false;
  }
  syncResetZoomBtn();
}

function getPlotRect(entry) {
  const rect = entry.box.getBoundingClientRect();
  const top = entry.gridTop || 24;
  const left = 56;
  const right = 16;
  const bottom = 24;
  return {
    rect,
    left,
    top,
    width: Math.max(40, rect.width - left - right),
    height: Math.max(40, rect.height - top - bottom),
  };
}

let _chartPanDrag = null;

function releaseChartInteractions() {
  if (_chartPanDrag) {
    _chartPanDrag.entry.box?.classList.remove('panning');
    _chartPanDrag = null;
  }
  for (const entry of state.charts.values()) {
    if (!entry.isInteracting) continue;
    entry.isInteracting = false;
    if (entry.pendingUpdate) {
      const pending = entry.pendingUpdate;
      entry.pendingUpdate = null;
      if (pending.dataSig !== entry.dataSig) {
        applyChartUpdate(entry, pending);
      }
    }
  }
}
window.addEventListener('pointermove', (e) => {
  if (!_chartPanDrag) return;
  const drag = _chartPanDrag;
  const dx = e.clientX - drag.startX;
  const dy = e.clientY - drag.startY;
  if (!drag.moved && Math.hypot(dx, dy) > 3) {
    drag.moved = true;
    drag.entry.box?.classList.add('panning');
  }
  if (!drag.moved) return;
  const nextX = drag.origX ? computePanWindow(drag.origX, -dx / drag.plotW) : undefined;
  const nextY = drag.origY ? computePanWindow(drag.origY, dy / drag.plotH) : undefined;
  if (nextX !== undefined || nextY !== undefined) {
    scheduleAxisZoom(drag.entry, nextX, nextY);
  }
});
window.addEventListener('pointerup', releaseChartInteractions);
window.addEventListener('pointercancel', releaseChartInteractions);
window.addEventListener('blur', releaseChartInteractions);

function inferAutoChartGroup(tab, key) {
  const low = String(key || '').toLowerCase();
  if (tab === 'opt') {
    if (low.includes('bootstrap')) return 'bootstrap';
    if (low.includes('grad')) return 'grad';
    if (low.includes('lr') || low.includes('learning_rate')) return 'lr';
    return 'policy';
  }
  if (tab === 'critic') {
    if (low.includes('decision') || low.includes('batch') || low.includes('learning_rate')) return 'schedule';
    return 'overall';
  }
  if (tab === 'signal') {
    if (low.includes('entropy') || low.includes('prob')) return 'entropy';
    if (low.includes('decision') || low.includes('count')) return 'volume';
    return 'advantage';
  }
  if (tab === 'sys') {
    if (low.includes('seconds') || low.endsWith('_s') || low.includes('throughput')) return 'perf';
    if (low.includes('gpu') || low.includes('memory') || low.includes('power') || low.includes('clock') || low.includes('temp') || low.includes('fan')) return 'gpu';
    return 'cpu_batch';
  }
  return 'other';
}

function resolveChartGroupId(tabId, spec) {
  if (tabId === 'overview') return spec.overview_group || spec.group || 'other';
  return spec.group || 'other';
}

function getChartGroupLabel(tabId, groupId) {
  const defs = Array.isArray(CHART_GROUPS[tabId]) ? CHART_GROUPS[tabId] : [];
  const found = defs.find(g => g.id === groupId);
  if (found && found.label) return found.label;
  if (groupId === 'other') return '其他指标';
  return groupId;
}

function groupChartsForTab(tabId, activeItems) {
  const defs = Array.isArray(CHART_GROUPS[tabId]) ? CHART_GROUPS[tabId] : [];
  if (!defs.length || activeItems.length <= 1) {
    return {
      grouped: false,
      groups: activeItems.length ? [{ id: 'all', label: '', key: `${tabId}:all`, items: activeItems }] : [],
    };
  }
  const buckets = new Map();
  for (const def of defs) {
    buckets.set(def.id, { id: def.id, label: def.label || def.id, key: `${tabId}:${def.id}`, items: [] });
  }
  for (const item of activeItems) {
    const gid = resolveChartGroupId(tabId, item.spec);
    if (!buckets.has(gid)) {
      buckets.set(gid, { id: gid, label: getChartGroupLabel(tabId, gid), key: `${tabId}:${gid}`, items: [] });
    }
    buckets.get(gid).items.push(item);
  }
  const groups = Array.from(buckets.values()).filter(g => g.items.length > 0);
  return { grouped: groups.length >= 2, groups };
}

function persistCollapsedGroups() {
  try {
    localStorage.setItem('autospire.collapsedGroups', JSON.stringify(Array.from(state.collapsedGroups)));
  } catch (_) {}
}

function setChartGroupCollapsed(groupKey, collapsed, sectionEl = null) {
  if (collapsed) state.collapsedGroups.add(groupKey);
  else state.collapsedGroups.delete(groupKey);
  persistCollapsedGroups();
  const grid = document.getElementById('chartsGrid');
  const targetSection = sectionEl || (grid && typeof grid.querySelector === 'function'
    ? grid.querySelector(`.chart-group[data-group-key="${groupKey}"]`)
    : null);
  if (targetSection) {
    targetSection.classList.toggle('collapsed', collapsed);
    const head = targetSection.querySelector?.('.chart-group-head');
    if (head) head.setAttribute('aria-expanded', collapsed ? 'false' : 'true');
  }
  if (!collapsed) {
    const resizeGroupCharts = () => {
      for (const entry of state.charts.values()) {
        if (entry.card?.closest?.(`.chart-group[data-group-key="${groupKey}"]`) || !targetSection) {
          try { entry.chart.resize(); } catch (_) {}
        }
      }
    };
    if (typeof requestAnimationFrame === 'function') requestAnimationFrame(resizeGroupCharts);
    else resizeGroupCharts();
  }
}

function expandChartGroupForSpec(spec) {
  if (!spec) return;
  const tabId = state.tab;
  const gid = resolveChartGroupId(tabId, spec);
  const key = `${tabId}:${gid}`;
  if (state.collapsedGroups.has(key)) {
    setChartGroupCollapsed(key, false);
  }
}

function getEffectiveCharts() {
  const knownRoundKeys = new Set();
  const knownCreditKeys = new Set();
  for (const c of CHARTS) {
    if (c.kind === 'round' && c.key) knownRoundKeys.add(c.key);
    if (c.kind === 'round_stack' && Array.isArray(c.stack_items)) {
      for (const it of c.stack_items) {
        if (it?.key) knownRoundKeys.add(it.key);
      }
    }
    if (Array.isArray(c.subsumed_keys)) {
      for (const k of c.subsumed_keys) knownRoundKeys.add(k);
    }
    if (c.kind === 'credit' && c.field) {
      const buckets = Array.isArray(c.buckets) && c.buckets.length ? c.buckets : ['combat', 'between_combat'];
      for (const b of buckets) knownCreditKeys.add('credit/' + b + '/' + c.field);
    }
  }
  const extraKeys = new Set();
  for (const runId of state.selected) {
    const data = state.seriesByRun[runId];
    if (!data || !data.round_metrics) continue;
    for (const [key, ys] of Object.entries(data.round_metrics)) {
      if (knownRoundKeys.has(key) || knownCreditKeys.has(key)) continue;
      if (Array.isArray(ys) && ys.some(v => v !== null && Number.isFinite(v))) {
        extraKeys.add(key);
      }
    }
  }
  if (!extraKeys.size) return CHARTS;
  const validTabs = new Set(TABS.map(t => t.id).filter(id => !['overview', 'eval', 'chars', 'changelog', 'model'].includes(id)));
  const extras = Array.from(extraKeys).sort().map(key => {
    const slash = key.indexOf('/');
    const prefix = slash > 0 ? key.slice(0, slash) : '';
    const suffix = slash > 0 ? key.slice(slash + 1) : key;
    const tab = validTabs.has(prefix) ? prefix : 'sys';
    const title = METRIC_LABELS[key] || METRIC_LABELS[suffix] || suffix;
    const spec = { id: 'auto:' + key, tab, group: inferAutoChartGroup(tab, key), title, kind: 'round', key, fmt: 'num4' };
    for (const rule of FORMAT_RULES) {
      const matched = (rule.match_contains && suffix.includes(rule.match_contains))
        || (rule.match_suffix && suffix.endsWith(rule.match_suffix));
      if (matched) {
        if (rule.fmt) spec.fmt = rule.fmt;
        if (typeof rule.smoothable === 'boolean') spec.smoothable = rule.smoothable;
        if (typeof rule.y_min === 'number') spec.y_min = rule.y_min;
        if (typeof rule.y_max === 'number') spec.y_max = rule.y_max;
        if (Array.isArray(rule.y_bounds)) spec.y_bounds = rule.y_bounds;
        break;
      }
    }
    return spec;
  });
  return CHARTS.concat(extras);
}

function exportSingleChart(spec) {
  const entry = state.charts.get(spec.id);
  if (!entry || !entry.chart) return;
  const dataUrl = entry.chart.getDataURL({
    type: 'png',
    pixelRatio: 2,
    backgroundColor: resolveCssColor('--bg-card'),
  });
  const a = document.createElement('a');
  a.href = dataUrl;
  a.download = `${spec.id}.png`;
  document.body.appendChild(a);
  a.click();
  if (a.parentNode) a.parentNode.removeChild(a);
}

function csvCell(v) {
  if (v === null || v === undefined) return '';
  const s = String(v);
  return /[",\n]/.test(s) ? `"${s.replaceAll('"', '""')}"` : s;
}

function buildChartCsv(series) {
  const list = Array.isArray(series) ? series : [];
  const stepSet = new Set();
  const maps = list.map((s) => {
    const m = new Map();
    const xs = Array.isArray(s.xs) ? s.xs : [];
    const ys = Array.isArray(s.ys) ? s.ys : [];
    for (let i = 0; i < xs.length; i++) {
      const x = xs[i];
      if (x === null || x === undefined) continue;
      stepSet.add(x);
      m.set(x, i < ys.length ? ys[i] : '');
    }
    return m;
  });
  const steps = Array.from(stepSet).sort((a, b) => a - b);
  const headers = ['round', ...list.map(s => s.label)];
  const lines = [headers.map(csvCell).join(',')];
  for (const step of steps) {
    const row = [step, ...maps.map(m => (m.has(step) ? m.get(step) : ''))];
    lines.push(row.map(csvCell).join(','));
  }
  return lines.join('\n') + '\n';
}

async function exportSingleChartCsv(spec) {
  const selected = [...state.selected];
  const primary = state.runs.find(r => r.id === selected[0]);
  const prefix = selected.length === 1
    ? (primary?.experiment || primary?.id || selected[0])
    : `compare-${selected.length}`;
  const fullByRun = {};
  await Promise.all(selected.map(async (runId) => {
    fullByRun[runId] = await fetchFullRunSeries(runId);
  }));
  const series = buildChartSeries(spec, fullByRun, selected);
  if (!series.length) return;
  downloadTextFile(`${prefix}-${spec.id}.csv`, buildChartCsv(series), 'text/csv;charset=utf-8');
}

function buildRunCsv(series) {
  const steps = Array.isArray(series?.round_steps) ? series.round_steps : [];
  const elapsed = Array.isArray(series?.round_elapsed) ? series.round_elapsed : [];
  const metrics = series?.round_metrics && typeof series.round_metrics === 'object' ? series.round_metrics : {};
  const metricKeys = Object.keys(metrics).sort();
  const trainChars = series?.train_chars && typeof series.train_chars === 'object' ? series.train_chars : {};
  const charCols = [];
  for (const field of Object.keys(trainChars).sort()) {
    const byChar = trainChars[field] || {};
    for (const ch of Object.keys(byChar).sort()) {
      charCols.push({ header: `char/${field}/${ch}`, values: byChar[ch] });
    }
  }
  const headers = ['round', 'elapsed_s', ...metricKeys, ...charCols.map(c => c.header)];
  const lines = [headers.map(csvCell).join(',')];
  for (let i = 0; i < steps.length; i++) {
    const row = [
      steps[i],
      i < elapsed.length ? elapsed[i] : '',
      ...metricKeys.map(k => (Array.isArray(metrics[k]) && i < metrics[k].length ? metrics[k][i] : '')),
      ...charCols.map(c => (Array.isArray(c.values) && i < c.values.length ? c.values[i] : '')),
    ];
    lines.push(row.map(csvCell).join(','));
  }
  return lines.join('\n') + '\n';
}

function downloadTextFile(filename, content, mime) {
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  if (a.parentNode) a.parentNode.removeChild(a);
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

async function fetchFullRunSeries(runId) {
  const res = await fetch(`/api/series?runs=${encodeURIComponent(runId)}&max_points=0`);
  if (!res.ok) throw new Error(`/api/series HTTP ${res.status}`);
  const data = await res.json();
  if (!data?.series?.[runId]) throw new Error(`Missing full series for ${runId}`);
  return data.series[runId];
}

function reportExportFailure(err) {
  console.error('Failed to fetch full series:', err);
  window.alert('未能获取完整数据，已取消导出。请稍后重试。');
}

function renderCharts() {
  const contentEl = document.getElementById('content');
  const prevScrollTop = contentEl.scrollTop;
  const grid = document.getElementById('chartsGrid');
  const modelWrap = document.getElementById('modelPanelWrap');
  const changelogWrap = document.getElementById('changelogPanelWrap');
  const resetZoomBtn = document.getElementById('resetZoomBtn');
  if (state.tab === 'model') {
    disposeCharts();
    grid.style.display = 'none';
    changelogWrap.style.display = 'none';
    modelWrap.style.display = '';
    if (resetZoomBtn) resetZoomBtn.style.display = 'none';
    renderModelTab();
    return;
  }
  if (state.tab === 'changelog') {
    disposeCharts();
    grid.style.display = 'none';
    modelWrap.style.display = 'none';
    changelogWrap.style.display = '';
    if (resetZoomBtn) resetZoomBtn.style.display = 'none';
    renderChangelogTab();
    return;
  }
  modelWrap.style.display = 'none';
  changelogWrap.style.display = 'none';
  grid.style.display = '';
  syncResetZoomBtn();
  if (!state.selected.length) {
    disposeCharts();
    grid.innerHTML = '<div class="empty">请先选择实验</div>';
    return;
  }
  if (typeof window.echarts === 'undefined') {
    disposeCharts();
    grid.innerHTML = '<div class="cdn-warn">图表组件加载失败，请检查网络后刷新。</div>';
    return;
  }
  applyGridLayout(false);
  const allCharts = getEffectiveCharts();
  const specs = state.tab === 'overview'
    ? allCharts.filter(c => c.overview)
    : allCharts.filter(c => c.tab === state.tab);

  const activeItems = [];
  for (const spec of specs) {
    const series = buildChartSeries(spec);
    if (series.length) activeItems.push({ spec, series });
  }
  if (!activeItems.length) {
    disposeCharts();
    grid.innerHTML = '<div class="empty">暂无数据</div>';
    return;
  }

  for (const placeholder of grid.querySelectorAll(':scope > .empty, :scope > .cdn-warn')) {
    placeholder.remove();
  }

  const activeIds = new Set(activeItems.map(item => item.spec.id));
  for (const [id, entry] of Array.from(state.charts.entries())) {
    if (!activeIds.has(id)) {
      try { entry.chart.dispose(); } catch (_) {}
      if (entry.card.parentNode) entry.card.parentNode.removeChild(entry.card);
      state.charts.delete(id);
    }
  }

  const theme = document.documentElement.getAttribute('data-theme') || 'dark';
  const isMobile = window.matchMedia('(max-width: 900px)').matches;
  const { grouped, groups } = groupChartsForTab(state.tab, activeItems);
  grid.classList.toggle('grouped', grouped);

  // Pass 1: batch all DOM insertions/reorders before reading layout widths to avoid layout thrashing.
  const workItems = [];
  const syncCardIntoContainer = (container, idx, { spec, series }) => {
    let latestText = '';
    if (series.length === 1) {
      const ys = series[0].ys;
      for (let i = ys.length - 1; i >= 0; i--) {
        if (ys[i] !== null) { latestText = fmtVal(ys[i], spec.fmt); break; }
      }
    }
    const existing = state.charts.get(spec.id);
    if (!existing) {
      const card = document.createElement('div');
      card.className = 'chart-card';
      card.dataset.chartId = spec.id;
      card.innerHTML = `
        <div class="chart-head">
          <div class="chart-title">${esc(spec.title)}</div>
          <div class="chart-latest">${latestText}</div>
        </div>
        <div class="echart-box"></div>
      `;
      const refNode = container.children ? (container.children[idx] || null) : null;
      if (typeof container.insertBefore === 'function') container.insertBefore(card, refNode);
      else container.appendChild(card);
      workItems.push({ spec, series, latestText, card, entry: null });
    } else {
      if (existing.latestEl.textContent !== latestText) {
        existing.latestEl.textContent = latestText;
      }
      const curAtIdx = container.children ? container.children[idx] : null;
      if (existing.card.parentNode !== container || curAtIdx !== existing.card) {
        const refNode = container.children ? (container.children[idx] || null) : null;
        if (typeof container.insertBefore === 'function') container.insertBefore(existing.card, refNode);
        else container.appendChild(existing.card);
      }
      workItems.push({ spec, series, latestText, card: existing.card, entry: existing });
    }
  };

  if (grouped) {
    const existingSections = new Map();
    if (typeof grid.querySelectorAll === 'function') {
      for (const sec of grid.querySelectorAll(':scope > .chart-group')) {
        if (sec.dataset?.groupKey) existingSections.set(sec.dataset.groupKey, sec);
      }
    }
    const activeGroupKeys = new Set(groups.map(g => g.key));
    for (const [k, sec] of existingSections.entries()) {
      if (!activeGroupKeys.has(k)) {
        if (sec.parentNode) sec.parentNode.removeChild(sec);
        existingSections.delete(k);
      }
    }
    const colsClass = normalizeCols(state.cols) !== 'auto' ? ' cols-fixed' : '';
    groups.forEach((group, gIdx) => {
      let section = existingSections.get(group.key);
      let groupGrid = section?.querySelector?.('.chart-group-grid') || null;
      const isCollapsed = state.collapsedGroups.has(group.key);
      if (!section) {
        section = document.createElement('section');
        section.className = 'chart-group' + (isCollapsed ? ' collapsed' : '');
        section.dataset.groupKey = group.key;
        const head = document.createElement('button');
        head.type = 'button';
        head.className = 'chart-group-head';
        head.setAttribute('aria-expanded', isCollapsed ? 'false' : 'true');
        head.innerHTML = `
          <svg class="chart-group-chevron" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="m6 9 6 6 6-6"/></svg>
          <span class="chart-group-title">${esc(group.label)}</span>
          <span class="chart-group-count">${group.items.length}</span>
          <span class="chart-group-rule" aria-hidden="true"></span>
        `;
        head.onclick = () => {
          setChartGroupCollapsed(group.key, !state.collapsedGroups.has(group.key), section);
        };
        groupGrid = document.createElement('div');
        groupGrid.className = 'chart-group-grid charts-grid' + colsClass;
        section.appendChild(head);
        section.appendChild(groupGrid);
      } else {
        section.classList.toggle('collapsed', isCollapsed);
        const head = section.querySelector?.('.chart-group-head');
        if (head) head.setAttribute('aria-expanded', isCollapsed ? 'false' : 'true');
        const titleEl = section.querySelector?.('.chart-group-title');
        if (titleEl && titleEl.textContent !== group.label) titleEl.textContent = group.label;
        const countEl = section.querySelector?.('.chart-group-count');
        const countText = String(group.items.length);
        if (countEl && countEl.textContent !== countText) countEl.textContent = countText;
        if (groupGrid && groupGrid.classList) {
          groupGrid.classList.toggle('cols-fixed', normalizeCols(state.cols) !== 'auto');
        }
      }
      const refSec = grid.children ? (grid.children[gIdx] || null) : null;
      if (refSec !== section) {
        if (typeof grid.insertBefore === 'function') grid.insertBefore(section, refSec);
        else grid.appendChild(section);
      }
      group.items.forEach((item, idx) => syncCardIntoContainer(groupGrid, idx, item));
    });
  } else {
    if (typeof grid.querySelectorAll === 'function') {
      for (const sec of grid.querySelectorAll(':scope > .chart-group')) {
        if (sec.parentNode) sec.parentNode.removeChild(sec);
      }
    }
    activeItems.forEach((item, idx) => syncCardIntoContainer(grid, idx, item));
  }

  // Pass 2: measure widths once and initialize/update ECharts instances.
  const gridWidth = grid.clientWidth || 0;
  for (let idx = 0; idx < workItems.length; idx++) {
    const { spec, series, card, entry: existing } = workItems[idx];
    let entry = existing;
    if (!entry) {
      const latestEl = card.querySelector('.chart-latest');
      const box = card.querySelector('.echart-box');
      const containerWidth = box.clientWidth || gridWidth;
      const widthBucket = Math.round(containerWidth / 40);
      const dataSig = computeChartDataSig(spec, series, theme, isMobile, widthBucket);
      const chart = echarts.init(box, null, { renderer: 'canvas' });
      chart.group = 'autospire';
      const initialOption = makeEChartOption(spec, series, { includeDataZoom: true, containerWidth });
      entry = {
        card,
        latestEl,
        box,
        chart,
        spec,
        dataSig,
        theme,
        gridTop: initialOption.grid?.top || 24,
        yZoomRange: null,
        boxZoomActive: false,
        legendSelected: null,
        lastPointer: null,
        isPointerInside: false,
        isInteracting: false,
        pendingUpdate: null,
      };
      box.addEventListener('pointermove', (e) => {
        const rect = box.getBoundingClientRect();
        entry.isPointerInside = true;
        entry.lastPointer = { x: e.clientX - rect.left, y: e.clientY - rect.top };
      });
      box.addEventListener('pointerleave', () => {
        entry.isPointerInside = false;
        entry.lastPointer = null;
      });
      box.addEventListener('pointerdown', (e) => {
        entry.isInteracting = true;
        if ((e.button === 0 || e.button === 1) && !entry.boxZoomActive && (state.zoomRange || entry.yZoomRange)) {
          const plot = getPlotRect(entry);
          const lx = e.clientX - plot.rect.left;
          const ly = e.clientY - plot.rect.top;
          if (lx >= plot.left && lx <= plot.left + plot.width && ly >= plot.top && ly <= plot.top + plot.height) {
            if (e.button === 1) e.preventDefault();
            _chartPanDrag = {
              entry,
              startX: e.clientX,
              startY: e.clientY,
              origX: state.zoomRange ? { ...state.zoomRange } : null,
              origY: entry.yZoomRange ? { ...entry.yZoomRange } : null,
              plotW: plot.width,
              plotH: plot.height,
              moved: false,
            };
          }
        }
      });
      box.addEventListener('wheel', (e) => {
        const plot = getPlotRect(entry);
        const intent = resolveWheelZoomIntent(e);
        if (intent) {
          e.preventDefault();
          const zoomDelta = resolveWheelZoomDelta(e);
          if (Math.abs(zoomDelta) < 1e-6) return;
          const factor = computeWheelZoomFactor(zoomDelta);
          const xFrac = (e.clientX - plot.rect.left - plot.left) / plot.width;
          const yFrac = 1 - (e.clientY - plot.rect.top - plot.top) / plot.height;
          const nextX = intent.zoomX ? computeZoomWindow(state.zoomRange, factor, xFrac) : undefined;
          const nextY = intent.zoomY ? computeZoomWindow(entry.yZoomRange, factor, yFrac) : undefined;
          scheduleAxisZoom(entry, nextX, nextY);
          return;
        }
        const { dx, dy } = resolveChartWheelPan(e, {
          hasXZoom: Boolean(state.zoomRange),
          hasYZoom: Boolean(entry.yZoomRange),
        });
        let nextX;
        let nextY;
        if (state.zoomRange && Math.abs(dx) > 0.5) {
          const candX = computePanWindow(state.zoomRange, dx / plot.width);
          if (candX && Math.abs(candX.start - state.zoomRange.start) > 1e-4) nextX = candX;
        }
        if (entry.yZoomRange && Math.abs(dy) > 0.5) {
          const candY = computePanWindow(entry.yZoomRange, -dy / plot.height);
          if (candY && Math.abs(candY.start - entry.yZoomRange.start) > 1e-4) nextY = candY;
        }
        if (nextX !== undefined && nextY === undefined && !e.shiftKey && Math.abs(dy) > Math.abs(dx) * 1.5) {
          nextX = undefined;
        }
        if (nextY !== undefined && nextX === undefined && Math.abs(dx) > Math.abs(dy) * 1.5) {
          nextY = undefined;
        }
        if (nextX !== undefined || nextY !== undefined) {
          e.preventDefault();
          scheduleAxisZoom(entry, nextX, nextY);
        }
      }, { passive: false, capture: true });
      let lastChartGestureScale = 1;
      box.addEventListener('gesturestart', (e) => {
        e.preventDefault();
        lastChartGestureScale = Number(e.scale) || 1;
      }, { passive: false });
      box.addEventListener('gesturechange', (e) => {
        e.preventDefault();
        const scaleNow = Number(e.scale) || 1;
        const ratio = scaleNow / (lastChartGestureScale || 1);
        lastChartGestureScale = scaleNow;
        if (!Number.isFinite(ratio) || ratio <= 0 || Math.abs(ratio - 1) < 1e-4) return;
        const plot = getPlotRect(entry);
        const xFrac = Number.isFinite(e.clientX) ? (e.clientX - plot.rect.left - plot.left) / plot.width : 0.5;
        const yFrac = Number.isFinite(e.clientY) ? 1 - (e.clientY - plot.rect.top - plot.top) / plot.height : 0.5;
        const factor = 1 / ratio;
        const nextX = computeZoomWindow(state.zoomRange, factor, xFrac);
        const nextY = computeZoomWindow(entry.yZoomRange, factor, yFrac);
        scheduleAxisZoom(entry, nextX, nextY);
      }, { passive: false });
      box.addEventListener('gestureend', (e) => {
        e.preventDefault();
        lastChartGestureScale = 1;
      }, { passive: false });
      box.addEventListener('dblclick', () => {
        if (hasAnyZoom()) resetAllZoom();
      });
      chart.on('takeGlobalCursor', (ev) => {
        entry.boxZoomActive = Boolean(ev && ev.key === 'dataZoomSelect' && ev.dataZoomSelectActive);
        syncChartZoomCursor(entry);
      });
      chart.on('legendselectchanged', (ev) => {
        entry.legendSelected = ev.selected || null;
      });
      chart.on('datazoom', () => {
        if (_syncingZoom) return;
        const opt = chart.getOption ? chart.getOption() : null;
        const dzList = Array.isArray(opt?.dataZoom) ? opt.dataZoom : [];
        let sawX = false;
        for (const dz of dzList) {
          if (typeof dz.start !== 'number' || typeof dz.end !== 'number') continue;
          const zoomed = dz.start > 0.25 || dz.end < 99.75;
          const nextRange = zoomed ? { start: dz.start, end: dz.end } : null;
          if (dz.id === 'dzX' || dz.xAxisIndex === 0 || (Array.isArray(dz.xAxisIndex) && dz.xAxisIndex.includes(0))) {
            state.zoomRange = nextRange;
            sawX = true;
          } else if (dz.id === 'dzY_' + spec.id || dz.yAxisIndex === 0 || (Array.isArray(dz.yAxisIndex) && dz.yAxisIndex.includes(0))) {
            entry.yZoomRange = nextRange;
          }
        }
        _syncingZoom = true;
        const finishSync = () => {
          try {
            if (sawX) {
              const sx = state.zoomRange ? state.zoomRange.start : 0;
              const ex = state.zoomRange ? state.zoomRange.end : 100;
              for (const other of state.charts.values()) {
                if (other === entry) continue;
                const oy = other.yZoomRange;
                dispatchSilentZoom(other.chart, [
                  { dataZoomId: 'dzX', start: sx, end: ex },
                  { dataZoomId: 'dzY_' + other.spec.id, start: oy ? oy.start : 0, end: oy ? oy.end : 100 },
                ]);
              }
            }
          } finally {
            _syncingZoom = false;
          }
          syncResetZoomBtn();
        };
        if (typeof queueMicrotask === 'function') queueMicrotask(finishSync);
        else Promise.resolve().then(finishSync);
      });
      chart.setOption(initialOption, true);
      state.charts.set(spec.id, entry);
      syncChartZoomCursor(entry);
    } else {
      const containerWidth = entry.box.clientWidth || gridWidth;
      const widthBucket = Math.round(containerWidth / 40);
      const dataSig = computeChartDataSig(spec, series, theme, isMobile, widthBucket);
      if (entry.dataSig !== dataSig) {
        const option = makeEChartOption(spec, series, {
          includeDataZoom: false,
          legendSelected: entry.legendSelected,
          containerWidth,
          yZoomRange: entry.yZoomRange,
        });
        const update = { option, dataSig, theme };
        if (entry.isInteracting) {
          entry.pendingUpdate = update;
        } else {
          entry.pendingUpdate = null;
          applyChartUpdate(entry, update);
        }
      } else if (entry.pendingUpdate) {
        entry.pendingUpdate = null;
      }
    }
  }

  const idsKey = activeItems.map(item => item.spec.id).join(',');
  if (idsKey !== state.connectedChartIds) {
    state.connectedChartIds = idsKey;
    echarts.connect('autospire');
  }
  if (Math.abs(contentEl.scrollTop - prevScrollTop) > 1) {
    contentEl.scrollTop = prevScrollTop;
  }
}
