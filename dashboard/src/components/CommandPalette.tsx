import { Fragment, useEffect, useMemo, useRef, useState } from "react";
import { type CommandItem, searchCommandItems } from "../lib/commands";

interface CommandPaletteProps {
  open: boolean;
  catalog: CommandItem[];
  onClose: () => void;
  onExecute: (item: CommandItem, opts: { multi: boolean }) => void;
}

const KIND_TITLES: Record<CommandItem["kind"], string> = {
  chart: "指标图表",
  tab: "页面标签",
  run: "实验列表",
};

export function CommandPalette({ open, catalog, onClose, onExecute }: CommandPaletteProps) {
  const [query, setQuery] = useState("");
  const [activeIdx, setActiveIdx] = useState(0);
  const inputRef = useRef<HTMLInputElement>(null);
  const listRef = useRef<HTMLDivElement>(null);

  const items = useMemo(() => (open ? searchCommandItems(query, catalog) : []), [open, query, catalog]);
  const clampedIdx = items.length ? Math.max(0, Math.min(activeIdx, items.length - 1)) : 0;

  useEffect(() => {
    if (!open) return;
    setQuery("");
    setActiveIdx(0);
    const raf = requestAnimationFrame(() => {
      inputRef.current?.focus();
      inputRef.current?.select();
    });
    return () => cancelAnimationFrame(raf);
  }, [open]);

  useEffect(() => {
    if (!open) return;
    const activeEl = listRef.current?.querySelector<HTMLElement>(`.cmd-item[data-cmd-idx="${clampedIdx}"]`);
    activeEl?.scrollIntoView?.({ block: "nearest" });
  }, [open, clampedIdx, items]);

  let lastKind = "";

  return (
    <div
      className={`modal-backdrop${open ? " open" : ""}`}
      id="cmdPaletteBackdrop"
      role="dialog"
      aria-modal="true"
      aria-label="快速搜索"
      onClick={(e) => { if (e.target === e.currentTarget) onClose(); }}
    >
      <div className="cmd-modal" id="cmdPalette">
        <div className="cmd-head">
          <svg className="svg-ico" style={{ width: 16, height: 16, color: "var(--muted)", flexShrink: 0 }} viewBox="0 0 24 24">
            <circle cx="11" cy="11" r="7" /><path d="m21 21-4.3-4.3" />
          </svg>
          <input
            ref={inputRef}
            id="cmdInput"
            type="text"
            placeholder="搜索指标名称、字段键、标签页或实验…"
            autoComplete="off"
            spellCheck={false}
            value={query}
            onChange={(e) => {
              setQuery(e.target.value);
              setActiveIdx(0);
            }}
            onKeyDown={(e) => {
              if (e.key === "ArrowDown") {
                e.preventDefault();
                if (items.length) setActiveIdx((clampedIdx + 1) % items.length);
              } else if (e.key === "ArrowUp") {
                e.preventDefault();
                if (items.length) setActiveIdx((clampedIdx - 1 + items.length) % items.length);
              } else if (e.key === "Enter") {
                e.preventDefault();
                if (items[clampedIdx]) onExecute(items[clampedIdx], { multi: e.shiftKey });
              }
            }}
          />
          <kbd className="kbd">Esc</kbd>
        </div>

        <div className="cmd-list" id="cmdList" ref={listRef}>
          {!items.length ? (
            <div className="empty" style={{ padding: "26px 12px" }}>未找到匹配的指标、页面或实验</div>
          ) : (
            items.map((item, idx) => {
              const showGroup = item.kind !== lastKind;
              lastKind = item.kind;
              return (
                <Fragment key={item.id}>
                  {showGroup && <div className="cmd-group-label">{KIND_TITLES[item.kind]}</div>}
                  <button
                    type="button"
                    className={`cmd-item${idx === clampedIdx ? " active" : ""}`}
                    data-cmd-idx={idx}
                    style={item.kind === "chart" && !item.hasData ? { opacity: 0.55 } : undefined}
                    onClick={(e) => onExecute(item, { multi: e.shiftKey })}
                  >
                    <div className="cmd-item-main">
                      <div className="cmd-item-title">{item.title}</div>
                      <div className="cmd-item-sub">
                        {item.subtitle}
                        {item.kind === "chart" && !item.hasData ? " · 当前实验无此指标数据" : ""}
                      </div>
                    </div>
                    <div className="cmd-item-right">
                      {item.value && <span className="cmd-item-val">{item.value}</span>}
                      <span className="cmd-item-badge">{item.badge}</span>
                    </div>
                  </button>
                </Fragment>
              );
            })
          )}
        </div>

        <div className="cmd-foot">
          <div className="cmd-foot-hints">
            <span><kbd className="kbd">↑</kbd><kbd className="kbd">↓</kbd> 选择</span>
            <span><kbd className="kbd">Enter</kbd> 跳转</span>
            <span><kbd className="kbd">Shift</kbd>+<kbd className="kbd">Enter</kbd> 对比实验</span>
          </div>
          <span id="cmdCount">{items.length} 项结果</span>
        </div>
      </div>
    </div>
  );
}
