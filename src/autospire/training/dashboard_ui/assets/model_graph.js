function layoutModelGraph(doc, expandedNames = null) {
  const mod = (Array.isArray(doc?.modules) && doc.modules[0]) || {};
  const rawNodes = Array.isArray(mod.nodes) ? mod.nodes : [];
  const expanded = expandedNames && typeof expandedNames.has === 'function'
    ? expandedNames
    : new Set(Array.isArray(expandedNames) ? expandedNames : []);
  const producerByTensor = new Map();
  const nodes = [];
  const groups = [];
  const subnodesByName = new Map();
  for (const n of rawNodes) {
    subnodesByName.set(n.name, Array.isArray(n.subnodes) ? n.subnodes : []);
  }

  const pushNode = (n, extra = {}) => {
    const idx = nodes.length;
    const inputs = (Array.isArray(n.inputs) ? n.inputs : []).map(i => i?.name || '').filter(Boolean);
    const outputs = (Array.isArray(n.outputs) ? n.outputs : []).map(o => o?.name || '').filter(Boolean);
    const attrs = Array.isArray(n.attributes) ? n.attributes : [];
    const attrMap = Object.fromEntries(attrs.map(a => [a.name, a.value]));
    for (const out of outputs) producerByTensor.set(out, idx);
    const subnodes = extra.groupId ? [] : (subnodesByName.get(n.name) || []);
    nodes.push({
      idx,
      name: n.name || `Node ${idx}`,
      kind: (n.type && n.type.name) || 'Module',
      inputs,
      outputs,
      attributes: attrs,
      paramCount: attrMap.parameter_count || '',
      paramShare: attrMap.parameter_share || '',
      hasSubnodes: subnodes.length > 0,
      groupId: extra.groupId || null,
      parentName: extra.parentName || null,
      parentKind: extra.parentKind || null,
      depth: 0,
    });
    return idx;
  };

  for (const n of rawNodes) {
    const subnodes = subnodesByName.get(n.name) || [];
    if (subnodes.length > 0 && expanded.has(n.name)) {
      const groupId = `group:${n.name}`;
      const memberIndices = [];
      for (const sub of subnodes) {
        memberIndices.push(pushNode(sub, {
          groupId,
          parentName: n.name,
          parentKind: (n.type && n.type.name) || 'Module',
        }));
      }
      groups.push({
        id: groupId,
        name: n.name,
        kind: (n.type && n.type.name) || 'Module',
        memberIndices,
      });
    } else {
      pushNode(n);
    }
  }

  const edgeSet = new Set();
  const edges = [];
  for (const node of nodes) {
    for (const inp of node.inputs) {
      const src = producerByTensor.get(inp);
      if (src !== undefined && src !== node.idx) {
        const key = `${src}->${node.idx}`;
        if (!edgeSet.has(key)) {
          edgeSet.add(key);
          edges.push({ from: src, to: node.idx, tensor: inp });
        }
      }
    }
  }
  for (let pass = 0; pass < nodes.length; pass++) {
    let changed = false;
    for (const e of edges) {
      if (nodes[e.to].depth <= nodes[e.from].depth) {
        nodes[e.to].depth = nodes[e.from].depth + 1;
        changed = true;
      }
    }
    if (!changed) break;
  }
  const layers = [];
  for (const node of nodes) {
    if (!layers[node.depth]) layers[node.depth] = [];
    layers[node.depth].push(node);
  }
  const expandableNames = rawNodes
    .filter(n => (subnodesByName.get(n.name) || []).length > 0)
    .map(n => n.name);
  return {
    metadata: Array.isArray(doc?.metadata) ? doc.metadata : [],
    inputs: (Array.isArray(mod.inputs) ? mod.inputs : []).map(i => i?.name || '').filter(Boolean),
    outputs: (Array.isArray(mod.outputs) ? mod.outputs : []).map(o => o?.name || '').filter(Boolean),
    layers: layers.filter(Boolean),
    nodes,
    edges,
    groups,
    expandableNames,
  };
}

function modelNodeTitle(name) {
  return MODEL_NODE_LABELS[name] || name;
}

function modelTypeTitle(kind) {
  return MODEL_TYPE_LABELS[kind] || kind;
}

function modelPortLabel(port) {
  const short = String(port).includes(':') ? String(port).split(':').pop() : String(port);
  return MODEL_PORT_LABELS[short] || short;
}

function roundedOrthoPath(pts, radius = 8) {
  if (!pts || pts.length < 2) return '';
  if (pts.length === 2) {
    return `M ${pts[0].x.toFixed(1)} ${pts[0].y.toFixed(1)} L ${pts[1].x.toFixed(1)} ${pts[1].y.toFixed(1)}`;
  }
  let d = `M ${pts[0].x.toFixed(1)} ${pts[0].y.toFixed(1)}`;
  for (let i = 1; i < pts.length - 1; i++) {
    const prev = pts[i - 1], cur = pts[i], next = pts[i + 1];
    const v1x = prev.x - cur.x, v1y = prev.y - cur.y;
    const v2x = next.x - cur.x, v2y = next.y - cur.y;
    const len1 = Math.hypot(v1x, v1y), len2 = Math.hypot(v2x, v2y);
    if (len1 < 0.5 || len2 < 0.5) continue;
    const r = Math.min(radius, len1 / 2, len2 / 2);
    const p1x = cur.x + (v1x / len1) * r, p1y = cur.y + (v1y / len1) * r;
    const p2x = cur.x + (v2x / len2) * r, p2y = cur.y + (v2y / len2) * r;
    d += ` L ${p1x.toFixed(1)} ${p1y.toFixed(1)} Q ${cur.x.toFixed(1)} ${cur.y.toFixed(1)}, ${p2x.toFixed(1)} ${p2y.toFixed(1)}`;
  }
  const last = pts[pts.length - 1];
  d += ` L ${last.x.toFixed(1)} ${last.y.toFixed(1)}`;
  return d;
}

const ELK_CDN_URL = 'https://cdn.jsdelivr.net/npm/elkjs@0.9.3/lib/elk.bundled.js';
let _elkLoader = null;
let _elkInstance = null;

function loadElk() {
  if (_elkInstance) return Promise.resolve(_elkInstance);
  if (typeof window.ELK === 'function') {
    _elkInstance = new window.ELK();
    return Promise.resolve(_elkInstance);
  }
  if (_elkLoader) return _elkLoader;
  _elkLoader = new Promise((resolve) => {
    const script = document.createElement('script');
    script.src = ELK_CDN_URL;
    script.async = true;
    script.onload = () => {
      _elkInstance = typeof window.ELK === 'function' ? new window.ELK() : null;
      resolve(_elkInstance);
    };
    script.onerror = () => resolve(null);
    document.head.appendChild(script);
  });
  return _elkLoader;
}

function buildElkSpec(graph, { nodeW, nodeH, subW, subH }) {
  const groupById = new Map((graph.groups || []).map(grp => [grp.id, grp]));
  const macroIdOf = (idx) => graph.nodes[idx]?.groupId || `n:${idx}`;
  const groupNodes = new Map();
  const children = [];
  const addedGroups = new Set();

  for (const node of graph.nodes) {
    if (node.groupId) {
      if (addedGroups.has(node.groupId)) continue;
      addedGroups.add(node.groupId);
      const grp = groupById.get(node.groupId);
      const gNode = {
        id: grp.id,
        layoutOptions: {
          'elk.algorithm': 'layered',
          'elk.direction': 'RIGHT',
          'elk.edgeRouting': 'ORTHOGONAL',
          'elk.spacing.nodeNode': '16',
          'elk.layered.spacing.nodeNodeBetweenLayers': '22',
          'elk.padding': '[top=38,left=14,bottom=14,right=14]',
        },
        children: grp.memberIndices.map(mIdx => ({
          id: `n:${mIdx}`,
          width: subW,
          height: subH,
        })),
        edges: [],
      };
      groupNodes.set(grp.id, gNode);
      children.push(gNode);
    } else {
      children.push({ id: `n:${node.idx}`, width: nodeW, height: nodeH });
    }
  }

  const rootEdges = [];
  const seenMacroEdges = new Set();
  for (let idx = 0; idx < graph.edges.length; idx++) {
    const e = graph.edges[idx];
    const fm = macroIdOf(e.from), tm = macroIdOf(e.to);
    if (fm === tm && groupNodes.has(fm)) {
      groupNodes.get(fm).edges.push({
        id: `e:${idx}`,
        sources: [`n:${e.from}`],
        targets: [`n:${e.to}`],
      });
    } else {
      const k = `${fm}->${tm}`;
      if (!seenMacroEdges.has(k)) {
        seenMacroEdges.add(k);
        rootEdges.push({
          id: `e:${idx}`,
          sources: [fm],
          targets: [tm],
        });
      }
    }
  }

  return {
    id: 'root',
    layoutOptions: {
      'elk.algorithm': 'layered',
      'elk.direction': 'DOWN',
      'elk.hierarchyHandling': 'SEPARATE_CHILDREN',
      'elk.edgeRouting': 'ORTHOGONAL',
      'elk.spacing.nodeNode': '26',
      'elk.spacing.edgeNode': '18',
      'elk.layered.spacing.nodeNodeBetweenLayers': '38',
      'elk.layered.spacing.edgeNodeBetweenLayers': '18',
      'elk.layered.nodePlacement.strategy': 'NETWORK_SIMPLEX',
      'elk.aspectRatio': '1.35',
      'elk.padding': '[top=20,left=20,bottom=20,right=20]',
    },
    children,
    edges: rootEdges,
  };
}

let _lastModelPreviewId = '';
let _modelRawDoc = null;
let _modelGraphCache = null;
let _expandedModelNodes = new Set();
let _selectedModelNode = 0;
let _modelMountSeq = 0;

function toggleModelNodeExpand(nodeName, focusName = null) {
  if (!_modelRawDoc) return;
  if (_expandedModelNodes.has(nodeName)) {
    _expandedModelNodes.delete(nodeName);
  } else {
    _expandedModelNodes.add(nodeName);
  }
  _modelGraphCache = layoutModelGraph(_modelRawDoc, _expandedModelNodes);
  mountModelGraph(_modelGraphCache, { focusName: focusName || nodeName });
}

function syncModelExpandAllBtn(graph) {
  const btn = document.getElementById('modelExpandAllBtn');
  if (!btn) return;
  const names = graph?.expandableNames || [];
  if (!names.length) {
    btn.style.display = 'none';
    return;
  }
  const allOpen = names.every(name => _expandedModelNodes.has(name));
  btn.style.display = '';
  btn.textContent = allOpen ? '全部收起' : '展开子结构';
}

function syncModelHighlights(host, graph) {
  if (!host || !graph) return;
  const node = graph.nodes[_selectedModelNode] || graph.nodes[0];
  const activeInputs = new Set(node ? node.inputs : []);
  const activeOutputs = new Set(node ? node.outputs : []);
  for (const path of host.querySelectorAll('.model-edge')) {
    const from = parseInt(path.getAttribute('data-from'), 10);
    const to = parseInt(path.getAttribute('data-to'), 10);
    const isRel = node && (from === node.idx || to === node.idx);
    path.classList.toggle('active', Boolean(isRel));
    path.classList.toggle('dim', Boolean(node && !isRel));
    path.setAttribute('marker-end', isRel ? 'url(#dagArrowActive)' : 'url(#dagArrow)');
  }
  for (const chip of host.querySelectorAll('.model-io-chip[data-port]')) {
    const port = chip.getAttribute('data-port');
    const dir = chip.getAttribute('data-dir');
    const match = dir === 'in' ? activeInputs.has(port) : activeOutputs.has(port);
    chip.classList.toggle('active', match);
  }
}

function localizeModelValue(attrName, value) {
  if (typeof value !== 'string') return String(localizeToken(value ?? ''));
  const direct = localizeToken(value);
  if (direct !== value) return String(direct);
  if (attrName === 'submodules' || attrName === 'parameters') {
    const colon = value.indexOf(':');
    if (colon > 0) {
      const rawKey = value.slice(0, colon).trim();
      const rest = value.slice(colon + 1).trim();
      const keyLabel = MODEL_NODE_LABELS[rawKey] || rawKey;
      const typeMatch = rest.match(/^([A-Za-z_][A-Za-z0-9_]*)(.*)$/);
      const localizedRest = typeMatch && MODEL_TYPE_LABELS[typeMatch[1]]
        ? `${MODEL_TYPE_LABELS[typeMatch[1]]}${typeMatch[2]}`
        : rest;
      return `${keyLabel}：${localizedRest}`;
    }
  }
  if (attrName === 'shape') {
    const typeMatch = value.match(/^([A-Za-z_][A-Za-z0-9_]*)(.*)$/);
    if (typeMatch && MODEL_TYPE_LABELS[typeMatch[1]]) {
      return `${MODEL_TYPE_LABELS[typeMatch[1]]}${typeMatch[2]}`;
    }
  }
  const mlpMatch = value.match(/^SwiGLU MLP:\s*(.+)$/);
  if (mlpMatch) return `SwiGLU 多层感知机：${mlpMatch[1]}`;
  return value;
}

function renderModelInspector(graph) {
  const insp = document.getElementById('modelInspector');
  if (!insp || !graph) return;
  const node = graph.nodes[_selectedModelNode] || graph.nodes[0];
  if (!node) {
    insp.innerHTML = '<div class="empty">无节点信息</div>';
    return;
  }
  const visibleAttrs = node.attributes.filter(a => !MODEL_ATTR_HIDDEN.has(a.name));
  const sharePct = parseFloat(String(node.paramShare || '').replace('%', ''));
  const hasShareBar = Number.isFinite(sharePct) && sharePct > 0;
  const attrRowsHtml = visibleAttrs.map((a) => {
    const label = MODEL_ATTR_LABELS[a.name] || a.name;
    const v = a.value;
    if (Array.isArray(v)) {
      const items = v.map(item => localizeModelValue(a.name, item));
      if (items.length <= 2 && items.join('、').length <= 22) {
        return `<div class="attr-row"><span class="attr-k">${esc(label)}</span><span class="attr-v">${esc(items.join('、'))}</span></div>`;
      }
      return `<div class="attr-row stacked"><span class="attr-k">${esc(label)}</span><div class="attr-chips">${items.map(it => `<span class="attr-chip">${esc(it)}</span>`).join('')}</div></div>`;
    }
    const text = (v && typeof v === 'object') ? formatConfigValue(v) : localizeModelValue(a.name, v ?? '');
    const stacked = text.length > 26;
    return `<div class="attr-row${stacked ? ' stacked' : ''}"><span class="attr-k">${esc(label)}</span><span class="attr-v">${esc(text)}</span></div>`;
  }).join('');
  const expandTarget = node.hasSubnodes ? node.name : node.parentName;
  const expandLabel = node.hasSubnodes ? '展开内部' : (node.parentName ? '收起分组' : '');
  insp.innerHTML = `
    <div>
      <div class="model-insp-head">
        <div class="model-insp-title-wrap">
          <div class="model-node-type">${esc(modelTypeTitle(node.kind))}</div>
          <div class="section-title">${esc(modelNodeTitle(node.name))}</div>
        </div>
        ${expandTarget ? `<button type="button" class="model-group-collapse" id="inspToggleExpandBtn">${esc(expandLabel)}</button>` : ''}
      </div>
      ${(node.paramCount || node.paramShare) ? `
        <div class="model-insp-meta">
          <span>${esc(node.paramCount ? `${node.paramCount} 参数` : '')}</span>
          <strong>${esc(node.paramShare || '')}</strong>
        </div>
        ${hasShareBar ? `<div class="model-insp-bar"><div class="model-insp-bar-fill" style="width:${Math.min(100, sharePct).toFixed(1)}%"></div></div>` : ''}
      ` : ''}
    </div>
    ${node.inputs.length ? `<div class="model-insp-sec"><div class="ckpt-group-label">输入</div><div class="model-io-row">${node.inputs.map(t => `<span class="model-io-chip">${esc(modelPortLabel(t))}</span>`).join('')}</div></div>` : ''}
    ${node.outputs.length ? `<div class="model-insp-sec"><div class="ckpt-group-label">输出</div><div class="model-io-row">${node.outputs.map(t => `<span class="model-io-chip">${esc(modelPortLabel(t))}</span>`).join('')}</div></div>` : ''}
    ${visibleAttrs.length ? `<div class="model-insp-sec">
      <div class="ckpt-group-label">配置参数</div>
      <div class="attr-list">${attrRowsHtml}</div>
    </div>` : ''}
  `;
  const inspBtn = insp.querySelector('#inspToggleExpandBtn');
  if (inspBtn && expandTarget) {
    inspBtn.addEventListener('click', () => toggleModelNodeExpand(expandTarget));
  }
}

async function mountModelGraph(graph, { focusName = null } = {}) {
  const host = document.getElementById('modelGraphHost');
  if (!host) return;
  const seq = ++_modelMountSeq;
  host.classList.remove('empty');
  syncModelExpandAllBtn(graph);
  const nodeW = 196, nodeH = 68, subW = 168, subH = 58, gapX = 24, gapY = 40;

  const pos = new Map();
  const groupBoxes = [];
  let canvasW = 480, canvasH = 140;
  let paths = '';

  const elk = await loadElk();
  if (seq !== _modelMountSeq) return;

  if (elk) {
    try {
      const laid = await elk.layout(buildElkSpec(graph, { nodeW, nodeH, subW, subH }));
      if (seq !== _modelMountSeq) return;
      canvasW = Math.max(480, Math.ceil(laid.width || 480));
      canvasH = Math.max(140, Math.ceil(laid.height || 140));
      const absOrigin = new Map([['root', { x: 0, y: 0 }]]);
      const groupById = new Map((graph.groups || []).map(grp => [grp.id, grp]));

      const walk = (item, ox, oy) => {
        const ax = ox + (item.x || 0), ay = oy + (item.y || 0);
        absOrigin.set(item.id, { x: ax, y: ay });
        if (String(item.id).startsWith('n:')) {
          const idx = parseInt(item.id.slice(2), 10);
          pos.set(idx, { x: ax, y: ay, w: item.width || nodeW, h: item.height || nodeH });
        } else if (groupById.has(item.id)) {
          groupBoxes.push({ ...groupById.get(item.id), x: ax, y: ay, w: item.width || 200, h: item.height || 90 });
        }
        for (const child of (item.children || [])) walk(child, ax, ay);
      };
      for (const child of (laid.children || [])) walk(child, 0, 0);

      const collectEdges = (item, defaultContainer) => {
        const out = [];
        for (const e of (item.edges || [])) {
          out.push({ edge: e, container: e.container || defaultContainer });
        }
        for (const child of (item.children || [])) {
          out.push(...collectEdges(child, child.id));
        }
        return out;
      };

      const laidEdges = collectEdges(laid, 'root');
      paths = laidEdges.map(({ edge, container }) => {
        const origIdx = parseInt(String(edge.id).slice(2), 10);
        const orig = graph.edges[origIdx];
        if (!orig) return '';
        const base = absOrigin.get(container) || { x: 0, y: 0 };
        const segs = [];
        for (const sec of (edge.sections || [])) {
          const pts = [];
          if (sec.startPoint) pts.push({ x: base.x + sec.startPoint.x, y: base.y + sec.startPoint.y });
          for (const bp of (sec.bendPoints || [])) pts.push({ x: base.x + bp.x, y: base.y + bp.y });
          if (sec.endPoint) pts.push({ x: base.x + sec.endPoint.x, y: base.y + sec.endPoint.y });
          const d = roundedOrthoPath(pts, 8);
          if (d) segs.push(d);
        }
        if (!segs.length) return '';
        const sameGroup = graph.nodes[orig.from]?.groupId && graph.nodes[orig.from]?.groupId === graph.nodes[orig.to]?.groupId;
        const isSkip = !sameGroup && (graph.nodes[orig.to]?.depth - graph.nodes[orig.from]?.depth) > 1;
        return `<path class="model-edge${isSkip ? ' skip' : ''}" data-from="${orig.from}" data-to="${orig.to}" d="${segs.join(' ')}" marker-end="url(#dagArrow)"/>`;
      }).join('');
    } catch (err) {
      console.error('ELK layout failed, using fallback:', err);
      pos.clear();
      groupBoxes.length = 0;
    }
  }

  if (!pos.size) {
    // Offline fallback: clean topological layered layout.
    const maxCols = Math.max(1, ...graph.layers.map(l => l.length));
    canvasW = Math.max(480, maxCols * nodeW + (maxCols - 1) * gapX + 40);
    canvasH = Math.max(140, graph.layers.length * nodeH + Math.max(0, graph.layers.length - 1) * gapY + 40);
    graph.layers.forEach((layer, rowIdx) => {
      const rowW = layer.length * nodeW + (layer.length - 1) * gapX;
      const startX = (canvasW - rowW) / 2;
      const y = 20 + rowIdx * (nodeH + gapY);
      layer.forEach((node, colIdx) => {
        pos.set(node.idx, { x: startX + colIdx * (nodeW + gapX), y, w: nodeW, h: nodeH });
      });
    });
    paths = graph.edges.map((e) => {
      const a = pos.get(e.from), b = pos.get(e.to);
      if (!a || !b) return '';
      const x1 = a.x + a.w / 2, y1 = a.y + a.h;
      const x2 = b.x + b.w / 2, y2 = b.y;
      const cy = (y1 + y2) / 2;
      const isSkip = (graph.nodes[e.to]?.depth - graph.nodes[e.from]?.depth) > 1;
      return `<path class="model-edge${isSkip ? ' skip' : ''}" data-from="${e.from}" data-to="${e.to}" d="M ${x1} ${y1} C ${x1} ${cy}, ${x2} ${cy}, ${x2} ${y2}" marker-end="url(#dagArrow)"/>`;
    }).join('');
  }

  let nextSelected = -1;
  if (focusName) {
    nextSelected = graph.nodes.findIndex(n => n.name === focusName || n.parentName === focusName);
  }
  if (nextSelected < 0) {
    nextSelected = graph.nodes.findIndex(n => n.name === 'scene' || n.kind.includes('Scene Transformer') || n.kind === 'TransformerStack');
  }
  _selectedModelNode = nextSelected >= 0 ? nextSelected : 0;

  const nodeCategory = (kind) => {
    const k = String(kind || '').toLowerCase();
    if (k.includes('critic')) return 'cat-critic';
    if (k.includes('swiglu') || k.includes('action')) return 'cat-action';
    if (k.includes('embed') || k.includes('encoder') || k.includes('token') || k.includes('film') || k.includes('binding') || k.includes('cross-attention') || k.includes('readout') || k.includes('rmsnorm') || k.includes('linear')) return 'cat-embed';
    return 'cat-scene';
  };
  const groupsHtml = groupBoxes.map(gb => `
    <div class="model-group" style="left:${gb.x}px;top:${gb.y}px;width:${gb.w}px;height:${gb.h}px">
      <div class="model-group-head">
        <span class="model-group-title">${esc(modelNodeTitle(gb.name))}</span>
        <button type="button" class="model-group-collapse" data-toggle-expand="${esc(gb.name)}">收起 ▴</button>
      </div>
    </div>
  `).join('');

  const nodesHtml = graph.nodes.map((node) => {
    const p = pos.get(node.idx);
    if (!p) return '';
    const isSub = Boolean(node.groupId);
    const title = modelNodeTitle(node.name);
    const typeLabel = modelTypeTitle(node.kind);
    const sub = isSub
      ? ([node.paramCount, node.paramShare].filter(Boolean).join(' · ') || `${node.inputs.length} 输入 · ${node.outputs.length} 输出`)
      : ([node.paramCount ? `${node.paramCount} 参数` : '', node.paramShare].filter(Boolean).join(' · ') || `${node.inputs.length} 输入 · ${node.outputs.length} 输出`);
    const sharePct = parseFloat(String(node.paramShare || '').replace('%', ''));
    const barHtml = Number.isFinite(sharePct) && sharePct > 0
      ? `<div class="model-node-bar"><div class="model-node-bar-fill" style="width:${Math.max(4, Math.min(100, sharePct)).toFixed(1)}%"></div></div>`
      : '';
    const expandBadge = node.hasSubnodes
      ? `<span class="node-expand-btn" data-toggle-expand="${esc(node.name)}">展开 ▾</span>`
      : '';
    return `
      <button type="button" class="model-node ${nodeCategory(node.parentKind || node.kind)}${isSub ? ' sub' : ''}${node.idx === _selectedModelNode ? ' selected' : ''}" data-node-idx="${node.idx}"
        style="left:${p.x}px;top:${p.y}px;width:${p.w}px;height:${p.h}px">
        <div class="model-node-top">
          <div class="model-node-type">${esc(typeLabel)}</div>
          ${expandBadge}
        </div>
        <div class="model-node-name" title="${esc(title)}">${esc(title)}</div>
        <div class="model-node-sub">${esc(sub)}</div>
        ${barHtml}
      </button>`;
  }).join('');

  const visibleMeta = graph.metadata.filter(m => !MODEL_META_HIDDEN.has(m.name));
  host.innerHTML = `
    ${visibleMeta.length ? `<div class="model-meta-strip">${visibleMeta.map(m => `<div class="model-pill"><span>${esc(MODEL_META_LABELS[m.name] || m.name)}</span><strong>${esc(m.value)}</strong></div>`).join('')}</div>` : ''}
    <div class="model-layout">
      <div class="model-canvas-wrap">
        ${graph.inputs.length ? `<div class="model-io-row"><span class="ckpt-group-label">输入</span>${graph.inputs.map(t => `<span class="model-io-chip" data-dir="in" data-port="${esc(t)}">${esc(modelPortLabel(t))}</span>`).join('')}</div>` : ''}
        <div class="model-viewport" id="modelViewport">
          <div class="model-stage" id="modelStage">
            <div class="model-dag" id="modelDagInner" style="width:${canvasW}px;height:${canvasH}px">
              ${groupsHtml}
              <svg class="model-svg" width="${canvasW}" height="${canvasH}">
                <defs>
                  <marker id="dagArrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="var(--edge-arrow)"/></marker>
                  <marker id="dagArrowActive" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="var(--accent)"/></marker>
                </defs>
                ${paths}
              </svg>
              ${nodesHtml}
            </div>
          </div>
          <div class="model-zoom-hud" title="鼠标拖拽或滚轮平移（Shift + 滚轮水平平移）· ${esc(getPlatformKeys(detectIsMacPlatform()).mod)} / ${esc(getPlatformKeys(detectIsMacPlatform()).alt)} + 滚轮缩放">
            <button type="button" class="model-zoom-btn" id="modelZoomOut" aria-label="缩小">−</button>
            <button type="button" class="model-zoom-btn" id="modelZoomPct" title="重置为 100%">100%</button>
            <button type="button" class="model-zoom-btn" id="modelZoomIn" aria-label="放大">+</button>
            <button type="button" class="model-zoom-btn" id="modelZoomFit">适应画布</button>
          </div>
        </div>
        ${graph.outputs.length ? `<div class="model-io-row"><span class="ckpt-group-label">输出</span>${graph.outputs.map(t => `<span class="model-io-chip" data-dir="out" data-port="${esc(t)}">${esc(modelPortLabel(t))}</span>`).join('')}</div>` : ''}
      </div>
      <div class="model-inspector" id="modelInspector"></div>
    </div>
  `;

  // Interactive pan & zoom viewport
  const viewport = host.querySelector('#modelViewport');
  const stage = host.querySelector('#modelStage');
  const pctBtn = host.querySelector('#modelZoomPct');
  const view = { x: 0, y: 0, scale: 1 };
  const clampScale = (s) => Math.max(0.35, Math.min(2.2, s));
  const applyTransform = () => {
    if (!stage) return;
    const tx = Math.round(view.x), ty = Math.round(view.y);
    stage.style.transform = Math.abs(view.scale - 1) < 0.002
      ? `translate(${tx}px, ${ty}px)`
      : `translate(${tx}px, ${ty}px) scale(${view.scale.toFixed(4)})`;
    if (pctBtn) pctBtn.textContent = Math.round(view.scale * 100) + '%';
  };
  const fitView = (minScale = 0.35) => {
    if (!viewport) return;
    const vw = viewport.clientWidth || 560;
    const vh = viewport.clientHeight || 520;
    const pad = 24;
    const rawFit = Math.min(1, (vw - pad) / canvasW, (vh - pad) / canvasH);
    const s = clampScale(Math.max(minScale, rawFit));
    view.scale = s;
    const selPos = pos.get(_selectedModelNode);
    if (s > rawFit + 0.01 && selPos) {
      view.x = vw / 2 - (selPos.x + selPos.w / 2) * s;
      view.y = Math.min(18, vh / 2 - (selPos.y + selPos.h / 2) * s);
    } else {
      view.x = (vw - canvasW * s) / 2;
      view.y = Math.max(12, (vh - canvasH * s) / 2);
    }
    applyTransform();
  };
  const zoomAround = (nextScale, cx, cy) => {
    const s = clampScale(nextScale);
    const ratio = s / view.scale;
    view.x = cx - (cx - view.x) * ratio;
    view.y = cy - (cy - view.y) * ratio;
    view.scale = s;
    applyTransform();
  };
  // Initial view keeps text sharp (>= 90%), allowing smooth omnidirectional panning for wider expanded graphs.
  fitView(0.9);

  if (window._dagResizeCleanup) window._dagResizeCleanup();
  let panState = null;
  const onPointerMove = (e) => {
    if (!panState) return;
    const dx = e.clientX - panState.startX;
    const dy = e.clientY - panState.startY;
    if (!panState.moved && Math.hypot(dx, dy) > 4) {
      panState.moved = true;
      viewport.classList.add('panning');
    }
    if (panState.moved) {
      view.x = panState.origX + dx;
      view.y = panState.origY + dy;
      applyTransform();
    }
  };
  const onPointerUp = () => {
    if (!panState) return;
    panState = null;
    if (viewport) viewport.classList.remove('panning');
  };
  if (viewport) {
    viewport.addEventListener('pointerdown', (e) => {
      if (e.button !== 0 && e.button !== 1) return;
      if (e.target.closest('.model-zoom-hud') || e.target.closest('[data-toggle-expand]')) return;
      if (e.button === 1) e.preventDefault();
      panState = { startX: e.clientX, startY: e.clientY, origX: view.x, origY: view.y, moved: false };
    });
    viewport.addEventListener('wheel', (e) => {
      e.preventDefault();
      if (resolveWheelZoomIntent(e)) {
        const rect = viewport.getBoundingClientRect();
        const zoomDelta = resolveWheelZoomDelta(e);
        if (Math.abs(zoomDelta) < 1e-6) return;
        const factor = 1 / computeWheelZoomFactor(zoomDelta);
        zoomAround(view.scale * factor, e.clientX - rect.left, e.clientY - rect.top);
      } else {
        const { dx, dy } = resolveWheelPanDelta(e);
        view.x -= dx;
        view.y -= dy;
        applyTransform();
      }
    }, { passive: false, capture: true });
    let lastGestureScale = 1;
    viewport.addEventListener('gesturestart', (e) => {
      e.preventDefault();
      lastGestureScale = Number(e.scale) || 1;
    }, { passive: false });
    viewport.addEventListener('gesturechange', (e) => {
      e.preventDefault();
      const scaleNow = Number(e.scale) || 1;
      const ratio = scaleNow / (lastGestureScale || 1);
      lastGestureScale = scaleNow;
      if (!Number.isFinite(ratio) || Math.abs(ratio - 1) < 1e-4) return;
      const rect = viewport.getBoundingClientRect();
      const cx = Number.isFinite(e.clientX) ? (e.clientX - rect.left) : rect.width / 2;
      const cy = Number.isFinite(e.clientY) ? (e.clientY - rect.top) : rect.height / 2;
      zoomAround(view.scale * ratio, cx, cy);
    }, { passive: false });
    viewport.addEventListener('gestureend', (e) => {
      e.preventDefault();
      lastGestureScale = 1;
    }, { passive: false });
  }
  const zoomCenter = (factor) => {
    const vw = viewport ? viewport.clientWidth : 560;
    const vh = viewport ? viewport.clientHeight : 520;
    zoomAround(view.scale * factor, vw / 2, vh / 2);
  };
  host.querySelector('#modelZoomIn')?.addEventListener('click', () => zoomCenter(1.2));
  host.querySelector('#modelZoomOut')?.addEventListener('click', () => zoomCenter(1 / 1.2));
  host.querySelector('#modelZoomFit')?.addEventListener('click', () => fitView(0.35));
  pctBtn?.addEventListener('click', () => {
    const vw = viewport ? viewport.clientWidth : 560;
    const vh = viewport ? viewport.clientHeight : 520;
    view.scale = 1;
    view.x = (vw - canvasW) / 2;
    view.y = Math.max(12, (vh - canvasH) / 2);
    applyTransform();
  });
  const onWindowResize = () => fitView(0.9);
  window.addEventListener('pointermove', onPointerMove);
  window.addEventListener('pointerup', onPointerUp);
  window.addEventListener('pointercancel', onPointerUp);
  window.addEventListener('resize', onWindowResize);
  window._dagResizeCleanup = () => {
    window.removeEventListener('pointermove', onPointerMove);
    window.removeEventListener('pointerup', onPointerUp);
    window.removeEventListener('pointercancel', onPointerUp);
    window.removeEventListener('resize', onWindowResize);
  };

  for (const toggleEl of host.querySelectorAll('[data-toggle-expand]')) {
    toggleEl.addEventListener('click', (e) => {
      e.stopPropagation();
      const targetName = toggleEl.getAttribute('data-toggle-expand');
      if (targetName) toggleModelNodeExpand(targetName);
    });
  }
  for (const btn of host.querySelectorAll('.model-node')) {
    btn.addEventListener('click', () => {
      _selectedModelNode = parseInt(btn.getAttribute('data-node-idx'), 10) || 0;
      for (const el of host.querySelectorAll('.model-node')) el.classList.toggle('selected', el === btn);
      syncModelHighlights(host, graph);
      renderModelInspector(graph);
    });
  }
  syncModelHighlights(host, graph);
  renderModelInspector(graph);
}

function renderModelTab() {
  const wrap = document.getElementById('modelPanelWrap');
  const primary = state.runs.find(r => r.id === state.selected[0]);
  if (!primary) {
    wrap.innerHTML = '<div class="empty">请先选择实验</div>';
    _lastModelPreviewId = '';
    return;
  }
  const previewUrl = `/api/model-preview/${encodeURIComponent(primary.id)}.json`;
  if (_lastModelPreviewId === primary.id && _modelGraphCache && wrap.querySelector('.model-panel')) return;
  _lastModelPreviewId = primary.id;
  _modelRawDoc = null;
  _modelGraphCache = null;
  _expandedModelNodes = new Set();
  const ms = formatModelScale(primary.config);
  const metaText = [ms.spec, ms.params].filter(Boolean).join(' · ');
  wrap.innerHTML = `
    <div class="model-panel">
      <div class="model-bar">
        <div class="model-bar-title">
          <strong>${esc(primary.name)}</strong>
          ${metaText ? `<span class="status-pill">${esc(metaText)}</span>` : ''}
        </div>
        <div class="model-bar-actions">
          <button type="button" class="btn" id="modelExpandAllBtn" style="display:none">展开子结构</button>
          <a class="btn" id="modelExportBtn" style="display:none" href="${esc(previewUrl)}" download="${esc(primary.id)}-model.json">导出 JSON</a>
        </div>
      </div>
      <div id="modelGraphHost" class="model-host empty">加载中…</div>
    </div>
  `;
  const expandAllBtn = wrap.querySelector('#modelExpandAllBtn');
  if (expandAllBtn) {
    expandAllBtn.addEventListener('click', () => {
      if (!_modelRawDoc || !_modelGraphCache) return;
      const names = _modelGraphCache.expandableNames || [];
      const allOpen = names.every(name => _expandedModelNodes.has(name));
      _expandedModelNodes = allOpen ? new Set() : new Set(names);
      _modelGraphCache = layoutModelGraph(_modelRawDoc, _expandedModelNodes);
      mountModelGraph(_modelGraphCache);
    });
  }
  fetch(previewUrl, { redirect: 'manual', credentials: 'same-origin' }).then(async (res) => {
    const host = document.getElementById('modelGraphHost');
    if (!host || _lastModelPreviewId !== primary.id) return;
    if (isAuthRequiredResponse(res)) {
      host.classList.remove('empty');
      host.innerHTML = renderAuthGate({
        message: '登录后可查看模型结构',
        authUrl: '/api/checkpoint-auth?tab=model',
        variant: 'model',
      });
      return;
    }
    if (!res.ok) {
      host.textContent = '暂无模型结构';
      return;
    }
    const exportBtn = document.getElementById('modelExportBtn');
    if (exportBtn) exportBtn.style.display = '';
    const doc = await res.json();
    _modelRawDoc = doc;
    _modelGraphCache = layoutModelGraph(doc, _expandedModelNodes);
    mountModelGraph(_modelGraphCache);
  }).catch(() => {
    const host = document.getElementById('modelGraphHost');
    if (host) host.textContent = '加载失败，请稍后重试';
  });
}
