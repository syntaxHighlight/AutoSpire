import type { PlatformKeys } from "../lib/commands";

interface ShortcutModalProps {
  open: boolean;
  platformKeys: PlatformKeys;
  onClose: () => void;
}

export function ShortcutModal({ open, platformKeys, onClose }: ShortcutModalProps) {
  return (
    <div
      className={`modal-backdrop${open ? " open" : ""}`}
      id="shortcutModalBackdrop"
      role="dialog"
      aria-modal="true"
      aria-label="键盘快捷键与交互说明"
      onClick={(e) => { if (e.target === e.currentTarget) onClose(); }}
    >
      <div className="shortcut-modal" id="shortcutModal">
        <div className="shortcut-head">
          <h2>键盘快捷键与交互操作</h2>
          <button type="button" className="icon-btn" id="shortcutCloseBtn" title="关闭 (Esc)" aria-label="关闭" onClick={onClose}>
            <svg viewBox="0 0 24 24"><path d="M18 6 6 18M6 6l12 12" /></svg>
          </button>
        </div>
        <div className="shortcut-body">
          <div>
            <div className="shortcut-sec-title">导航与搜索</div>
            <div className="shortcut-rows">
              <div className="shortcut-row">
                <span>打开快速搜索（指标 / 页面 / 实验）</span>
                <span className="shortcut-keys"><kbd className="kbd" data-search-kbd="">{platformKeys.searchKbd}</kbd><kbd className="kbd">/</kbd></span>
              </div>
              <div className="shortcut-row">
                <span>切换第 1–10 个标签页</span>
                <span className="shortcut-keys"><kbd className="kbd">1</kbd>–<kbd className="kbd">9</kbd><kbd className="kbd">0</kbd></span>
              </div>
              <div className="shortcut-row">
                <span>切换上一页 / 下一页</span>
                <span className="shortcut-keys"><kbd className="kbd">[</kbd><kbd className="kbd">]</kbd></span>
              </div>
              <div className="shortcut-row">
                <span>展开或收起实验侧边栏</span>
                <span className="shortcut-keys"><kbd className="kbd">B</kbd></span>
              </div>
              <div className="shortcut-row">
                <span>多选对比多个实验</span>
                <span className="shortcut-keys"><kbd className="kbd" data-mod-key="">{platformKeys.mod}</kbd>+<span>点击实验</span></span>
              </div>
            </div>
          </div>

          <div>
            <div className="shortcut-sec-title">视图与显示设置</div>
            <div className="shortcut-rows">
              <div className="shortcut-row"><span>展开或收起图表显示设置栏</span><span className="shortcut-keys"><kbd className="kbd">S</kbd><kbd className="kbd">,</kbd></span></div>
              <div className="shortcut-row"><span>切换主题（跟随系统 / 深色 / 浅色）</span><span className="shortcut-keys"><kbd className="kbd">T</kbd></span></div>
              <div className="shortcut-row"><span>切换 X 轴线性 / 对数尺度</span><span className="shortcut-keys"><kbd className="kbd">X</kbd></span></div>
              <div className="shortcut-row"><span>切换 Y 轴线性 / 对数尺度</span><span className="shortcut-keys"><kbd className="kbd">Y</kbd></span></div>
              <div className="shortcut-row"><span>立即刷新实验数据</span><span className="shortcut-keys"><kbd className="kbd">R</kbd></span></div>
              <div className="shortcut-row"><span>打开或关闭快捷键说明</span><span className="shortcut-keys"><kbd className="kbd">?</kbd></span></div>
            </div>
          </div>

          <div>
            <div className="shortcut-sec-title">图表缩放与平移</div>
            <div className="shortcut-rows">
              <div className="shortcut-row">
                <span>双轴同时缩放（以光标为中心）</span>
                <span className="shortcut-keys">
                  <kbd className="kbd" data-mod-key="">{platformKeys.mod}</kbd> / <kbd className="kbd" data-alt-key="">{platformKeys.alt}</kbd>+<kbd className="kbd">滚轮</kbd><span>/ 双指捏合</span>
                </span>
              </div>
              <div className="shortcut-row">
                <span>仅缩放 Y 轴</span>
                <span className="shortcut-keys"><kbd className="kbd">Shift</kbd>+<kbd className="kbd" data-mod-key="">{platformKeys.mod}</kbd>+<kbd className="kbd">滚轮</kbd></span>
              </div>
              <div className="shortcut-row">
                <span>仅缩放 X 轴</span>
                <span className="shortcut-keys"><kbd className="kbd" data-alt-key="">{platformKeys.alt}</kbd>+<kbd className="kbd" data-mod-key="">{platformKeys.mod}</kbd>+<kbd className="kbd">滚轮</kbd></span>
              </div>
              <div className="shortcut-row"><span>框选双轴区域放大</span><span className="shortcut-keys"><span>图表右上角框选工具</span></span></div>
              <div className="shortcut-row"><span>缩放后平移视图</span><span className="shortcut-keys"><span>鼠标拖拽 · </span><kbd className="kbd">Shift</kbd>+<kbd className="kbd">滚轮</kbd><span>水平平移 / 触控板滑动</span></span></div>
              <div className="shortcut-row"><span>重置所有图表缩放</span><span className="shortcut-keys"><kbd className="kbd">Z</kbd><kbd className="kbd">Esc</kbd><span>或双击图表</span></span></div>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
