import type { ModelGraphAttr, ModelGraphDoc, ModelGraphMeta, ModelGraphRawNode } from "../types/api";
import type { NormalizedDashboardConfig } from "../types/config";
import { localizeToken } from "./format";

export interface ModelGraphNode {
  idx: number;
  name: string;
  kind: string;
  inputs: string[];
  outputs: string[];
  attributes: ModelGraphAttr[];
  paramCount: string;
  paramShare: string;
  hasSubnodes: boolean;
  groupId: string | null;
  parentName: string | null;
  parentKind: string | null;
  depth: number;
}

export interface ModelGraphEdge {
  from: number;
  to: number;
  tensor: string;
}

export interface ModelGraphGroup {
  id: string;
  name: string;
  kind: string;
  memberIndices: number[];
}

export interface ModelGraphLayout {
  metadata: ModelGraphMeta[];
  inputs: string[];
  outputs: string[];
  layers: ModelGraphNode[][];
  nodes: ModelGraphNode[];
  edges: ModelGraphEdge[];
  groups: ModelGraphGroup[];
  expandableNames: string[];
}

export function layoutModelGraph(
  doc: ModelGraphDoc | null | undefined,
  expandedNames: Set<string> | string[] | null = null,
): ModelGraphLayout {
  const mod = Array.isArray(doc?.modules) && doc.modules[0] ? doc.modules[0] : {};
  const rawNodes = Array.isArray(mod.nodes) ? mod.nodes : [];
  const expanded = expandedNames instanceof Set
    ? expandedNames
    : new Set(Array.isArray(expandedNames) ? expandedNames : []);
  const producerByTensor = new Map<string, number>();
  const nodes: ModelGraphNode[] = [];
  const groups: ModelGraphGroup[] = [];
  const subnodesByName = new Map<string, ModelGraphRawNode[]>();
  for (const n of rawNodes) {
    subnodesByName.set(n.name, Array.isArray(n.subnodes) ? n.subnodes : []);
  }

  const pushNode = (
    n: ModelGraphRawNode,
    extra: { groupId?: string; parentName?: string; parentKind?: string } = {},
  ): number => {
    const idx = nodes.length;
    const inputs = (Array.isArray(n.inputs) ? n.inputs : []).map((i) => i?.name || "").filter(Boolean);
    const outputs = (Array.isArray(n.outputs) ? n.outputs : []).map((o) => o?.name || "").filter(Boolean);
    const attrs = Array.isArray(n.attributes) ? n.attributes : [];
    const attrMap = Object.fromEntries(attrs.map((a) => [a.name, a.value]));
    for (const out of outputs) producerByTensor.set(out, idx);
    const subnodes = extra.groupId ? [] : (subnodesByName.get(n.name) || []);
    nodes.push({
      idx,
      name: n.name || `Node ${idx}`,
      kind: n.type?.name || "Module",
      inputs,
      outputs,
      attributes: attrs,
      paramCount: typeof attrMap.parameter_count === "string" ? attrMap.parameter_count : "",
      paramShare: typeof attrMap.parameter_share === "string" ? attrMap.parameter_share : "",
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
      const memberIndices: number[] = [];
      for (const sub of subnodes) {
        memberIndices.push(pushNode(sub, {
          groupId,
          parentName: n.name,
          parentKind: n.type?.name || "Module",
        }));
      }
      groups.push({
        id: groupId,
        name: n.name,
        kind: n.type?.name || "Module",
        memberIndices,
      });
    } else {
      pushNode(n);
    }
  }

  const edgeSet = new Set<string>();
  const edges: ModelGraphEdge[] = [];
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
  const layers: ModelGraphNode[][] = [];
  for (const node of nodes) {
    if (!layers[node.depth]) layers[node.depth] = [];
    layers[node.depth].push(node);
  }
  const expandableNames = rawNodes
    .filter((n) => (subnodesByName.get(n.name) || []).length > 0)
    .map((n) => n.name);

  return {
    metadata: Array.isArray(doc?.metadata) ? doc.metadata : [],
    inputs: (Array.isArray(mod.inputs) ? mod.inputs : []).map((i) => i?.name || "").filter(Boolean),
    outputs: (Array.isArray(mod.outputs) ? mod.outputs : []).map((o) => o?.name || "").filter(Boolean),
    layers: layers.filter(Boolean),
    nodes,
    edges,
    groups,
    expandableNames,
  };
}

export function modelNodeTitle(name: string, cfg: NormalizedDashboardConfig): string {
  return cfg.modelNodeLabels[name] || name;
}

export function modelTypeTitle(kind: string, cfg: NormalizedDashboardConfig): string {
  return cfg.modelTypeLabels[kind] || kind;
}

export function modelPortLabel(port: string, cfg: NormalizedDashboardConfig): string {
  const s = String(port);
  const short = s.includes(":") ? (s.split(":").pop() || s) : s;
  return cfg.modelPortLabels[short] || short;
}

export function localizeModelValue(attrName: string, value: unknown, cfg: NormalizedDashboardConfig): string {
  if (typeof value !== "string") return String(localizeToken(value ?? "", cfg));
  const direct = localizeToken(value, cfg);
  if (direct !== value) return String(direct);
  if (attrName === "submodules" || attrName === "parameters") {
    const colon = value.indexOf(":");
    if (colon > 0) {
      const rawKey = value.slice(0, colon).trim();
      const rest = value.slice(colon + 1).trim();
      const keyLabel = cfg.modelNodeLabels[rawKey] || rawKey;
      const typeMatch = rest.match(/^([A-Za-z_][A-Za-z0-9_]*)(.*)$/);
      const localizedRest = typeMatch && cfg.modelTypeLabels[typeMatch[1]]
        ? `${cfg.modelTypeLabels[typeMatch[1]]}${typeMatch[2]}`
        : rest;
      return `${keyLabel}：${localizedRest}`;
    }
  }
  if (attrName === "shape") {
    const typeMatch = value.match(/^([A-Za-z_][A-Za-z0-9_]*)(.*)$/);
    if (typeMatch && cfg.modelTypeLabels[typeMatch[1]]) {
      return `${cfg.modelTypeLabels[typeMatch[1]]}${typeMatch[2]}`;
    }
  }
  const mlpMatch = value.match(/^SwiGLU MLP:\s*(.+)$/);
  if (mlpMatch) return `SwiGLU 多层感知机：${mlpMatch[1]}`;
  return value;
}

export function roundedOrthoPath(pts: Array<{ x: number; y: number }>, radius = 8): string {
  if (!pts || pts.length < 2) return "";
  if (pts.length === 2) {
    return `M ${pts[0].x.toFixed(1)} ${pts[0].y.toFixed(1)} L ${pts[1].x.toFixed(1)} ${pts[1].y.toFixed(1)}`;
  }
  let d = `M ${pts[0].x.toFixed(1)} ${pts[0].y.toFixed(1)}`;
  for (let i = 1; i < pts.length - 1; i++) {
    const prev = pts[i - 1];
    const cur = pts[i];
    const next = pts[i + 1];
    const v1x = prev.x - cur.x;
    const v1y = prev.y - cur.y;
    const v2x = next.x - cur.x;
    const v2y = next.y - cur.y;
    const len1 = Math.hypot(v1x, v1y);
    const len2 = Math.hypot(v2x, v2y);
    if (len1 < 0.5 || len2 < 0.5) continue;
    const r = Math.min(radius, len1 / 2, len2 / 2);
    const p1x = cur.x + (v1x / len1) * r;
    const p1y = cur.y + (v1y / len1) * r;
    const p2x = cur.x + (v2x / len2) * r;
    const p2y = cur.y + (v2y / len2) * r;
    d += ` L ${p1x.toFixed(1)} ${p1y.toFixed(1)} Q ${cur.x.toFixed(1)} ${cur.y.toFixed(1)}, ${p2x.toFixed(1)} ${p2y.toFixed(1)}`;
  }
  const last = pts[pts.length - 1];
  d += ` L ${last.x.toFixed(1)} ${last.y.toFixed(1)}`;
  return d;
}

export interface ElkChildNode {
  id: string;
  x?: number;
  y?: number;
  width?: number;
  height?: number;
  layoutOptions?: Record<string, string>;
  children?: ElkChildNode[];
  edges?: ElkEdgeSpec[];
}

export interface ElkEdgeSpec {
  id: string;
  sources: string[];
  targets: string[];
  container?: string;
  sections?: Array<{
    startPoint?: { x: number; y: number };
    endPoint?: { x: number; y: number };
    bendPoints?: Array<{ x: number; y: number }>;
  }>;
}

export interface ElkInstanceLike {
  layout(graph: ElkChildNode): Promise<ElkChildNode>;
}

let elkInstancePromise: Promise<ElkInstanceLike | null> | null = null;

export function loadElk(): Promise<ElkInstanceLike | null> {
  if (!elkInstancePromise) {
    elkInstancePromise = import("elkjs/lib/elk.bundled.js")
      .then((mod) => {
        const Ctor = (mod.default ?? mod) as new () => ElkInstanceLike;
        return typeof Ctor === "function" ? new Ctor() : null;
      })
      .catch(() => null);
  }
  return elkInstancePromise;
}

export function buildElkSpec(
  graph: ModelGraphLayout,
  { nodeW, nodeH, subW, subH }: { nodeW: number; nodeH: number; subW: number; subH: number },
): ElkChildNode {
  const groupById = new Map(graph.groups.map((grp) => [grp.id, grp]));
  const macroIdOf = (idx: number) => graph.nodes[idx]?.groupId || `n:${idx}`;
  const groupNodes = new Map<string, ElkChildNode>();
  const bankIdByMember = new Map<number, string>();
  const children: ElkChildNode[] = [];
  const addedGroups = new Set<string>();

  // Pre-collect intra-group edges per group so wide parallel banks (>4 siblings with
  // identical predecessors/successors, e.g. Critic's 17 parallel input embeddings) wrap
  // into a compact 4-column grid instead of stretching horizontally.
  const intraEdgesByGroup = new Map<string, Array<{ idx: number; from: number; to: number }>>();
  for (let idx = 0; idx < graph.edges.length; idx++) {
    const e = graph.edges[idx];
    const fm = macroIdOf(e.from);
    const tm = macroIdOf(e.to);
    if (fm === tm && groupById.has(fm)) {
      const list = intraEdgesByGroup.get(fm) || [];
      list.push({ idx, from: e.from, to: e.to });
      intraEdgesByGroup.set(fm, list);
    }
  }

  for (const node of graph.nodes) {
    if (node.groupId) {
      if (addedGroups.has(node.groupId)) continue;
      addedGroups.add(node.groupId);
      const grp = groupById.get(node.groupId)!;
      const intra = intraEdgesByGroup.get(grp.id) || [];
      const inMap = new Map<number, number[]>();
      const outMap = new Map<number, number[]>();
      for (const mIdx of grp.memberIndices) {
        inMap.set(mIdx, []);
        outMap.set(mIdx, []);
      }
      for (const e of intra) {
        inMap.get(e.to)?.push(e.from);
        outMap.get(e.from)?.push(e.to);
      }
      const sigGroups = new Map<string, number[]>();
      for (const mIdx of grp.memberIndices) {
        const ins = (inMap.get(mIdx) || []).slice().sort((a, b) => a - b).join(",");
        const outs = (outMap.get(mIdx) || []).slice().sort((a, b) => a - b).join(",");
        const sig = `${ins}|${outs}`;
        const list = sigGroups.get(sig) || [];
        list.push(mIdx);
        sigGroups.set(sig, list);
      }

      const groupChildren: ElkChildNode[] = [];
      const placed = new Set<number>();
      let bankCounter = 0;
      const bankGapX = 12;
      const bankGapY = 12;
      const bankPad = 8;

      for (const mIdx of grp.memberIndices) {
        if (placed.has(mIdx)) continue;
        const ins = (inMap.get(mIdx) || []).slice().sort((a, b) => a - b).join(",");
        const outs = (outMap.get(mIdx) || []).slice().sort((a, b) => a - b).join(",");
        const peers = sigGroups.get(`${ins}|${outs}`) || [mIdx];
        if (peers.length > 4) {
          const bankId = `${grp.id}:bank:${bankCounter++}`;
          const cols = Math.min(4, Math.ceil(Math.sqrt(peers.length)));
          const rows = Math.ceil(peers.length / cols);
          const bankChildren: ElkChildNode[] = peers.map((pIdx, order) => {
            placed.add(pIdx);
            bankIdByMember.set(pIdx, bankId);
            const col = order % cols;
            const row = Math.floor(order / cols);
            return {
              id: `n:${pIdx}`,
              x: bankPad + col * (subW + bankGapX),
              y: bankPad + row * (subH + bankGapY),
              width: subW,
              height: subH,
            };
          });
          groupChildren.push({
            id: bankId,
            width: bankPad * 2 + cols * subW + (cols - 1) * bankGapX,
            height: bankPad * 2 + rows * subH + (rows - 1) * bankGapY,
            layoutOptions: { "elk.algorithm": "fixed" },
            children: bankChildren,
          });
        } else {
          placed.add(mIdx);
          groupChildren.push({ id: `n:${mIdx}`, width: subW, height: subH });
        }
      }

      const groupEdges: ElkEdgeSpec[] = [];
      const seenGroupEdges = new Set<string>();
      for (const e of intra) {
        const srcId = bankIdByMember.get(e.from) || `n:${e.from}`;
        const dstId = bankIdByMember.get(e.to) || `n:${e.to}`;
        if (srcId === dstId) continue;
        const k = `${srcId}->${dstId}`;
        if (!seenGroupEdges.has(k)) {
          seenGroupEdges.add(k);
          groupEdges.push({ id: `e:${e.idx}`, sources: [srcId], targets: [dstId] });
        }
      }

      const gNode: ElkChildNode = {
        id: grp.id,
        layoutOptions: {
          "elk.algorithm": "layered",
          "elk.direction": "DOWN",
          "elk.edgeRouting": "ORTHOGONAL",
          "elk.spacing.nodeNode": "16",
          "elk.layered.spacing.nodeNodeBetweenLayers": "22",
          "elk.padding": "[top=40,left=16,bottom=16,right=16]",
        },
        children: groupChildren,
        edges: groupEdges,
      };
      groupNodes.set(grp.id, gNode);
      children.push(gNode);
    } else {
      children.push({ id: `n:${node.idx}`, width: nodeW, height: nodeH });
    }
  }

  const rootEdges: ElkEdgeSpec[] = [];
  const seenMacroEdges = new Set<string>();
  for (let idx = 0; idx < graph.edges.length; idx++) {
    const e = graph.edges[idx];
    const fm = macroIdOf(e.from);
    const tm = macroIdOf(e.to);
    if (fm === tm && groupNodes.has(fm)) continue;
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

  return {
    id: "root",
    layoutOptions: {
      "elk.algorithm": "layered",
      "elk.direction": "DOWN",
      "elk.hierarchyHandling": "SEPARATE_CHILDREN",
      "elk.edgeRouting": "ORTHOGONAL",
      "elk.spacing.nodeNode": "26",
      "elk.spacing.edgeNode": "18",
      "elk.layered.spacing.nodeNodeBetweenLayers": "38",
      "elk.layered.spacing.edgeNodeBetweenLayers": "18",
      "elk.layered.nodePlacement.strategy": "NETWORK_SIMPLEX",
      "elk.aspectRatio": "1.35",
      "elk.padding": "[top=20,left=20,bottom=20,right=20]",
    },
    children,
    edges: rootEdges,
  };
}
