import { fmtRawTraceMax, formatColsLabel, normalizeCols } from "../lib/format";

interface ViewSettingsBarProps {
  open: boolean;
  smoothing: number;
  onSmoothingChange: (value: number) => void;
  rawTraceMax: number;
  onRawTraceMaxChange: (value: number) => void;
  cols: string;
  onColsChange: (value: string) => void;
  chartHeight: number;
  onChartHeightChange: (value: number) => void;
  pollMs: number;
  onPollMsChange: (value: number) => void;
  xScale: "linear" | "log";
  onXScaleChange: (value: "linear" | "log") => void;
  yScale: "linear" | "log";
  onYScaleChange: (value: "linear" | "log") => void;
}

export function ViewSettingsBar({
  open,
  smoothing,
  onSmoothingChange,
  rawTraceMax,
  onRawTraceMaxChange,
  cols,
  onColsChange,
  chartHeight,
  onChartHeightChange,
  pollMs,
  onPollMsChange,
  xScale,
  onXScaleChange,
  yScale,
  onYScaleChange,
}: ViewSettingsBarProps) {
  return (
    <div className={`view-settings-bar${open ? " open" : ""}`} id="viewSettingsBar" aria-label="图表显示设置">
      <div className="view-settings-group">
        <label className="ctrl">
          平滑系数
          <span className="ctrl-right">
            <input
              id="smoothSlider"
              type="range"
              min="0"
              max="0.95"
              step="0.05"
              value={smoothing}
              onChange={(e) => onSmoothingChange(parseFloat(e.target.value))}
            />
            <span className="val-num" id="smoothVal">{smoothing.toFixed(2)}</span>
          </span>
        </label>
        <label className="ctrl" title="显示原始曲线的系列数上限">
          原始曲线
          <span className="ctrl-right">
            <input
              id="rawTraceSlider"
              type="range"
              min="0"
              max="9"
              step="1"
              value={rawTraceMax}
              onChange={(e) => onRawTraceMaxChange(parseInt(e.target.value, 10) || 0)}
            />
            <span className="val-num" id="rawTraceVal">{fmtRawTraceMax(rawTraceMax)}</span>
          </span>
        </label>
      </div>
      <span className="view-settings-sep" aria-hidden="true" />
      <div className="view-settings-group">
        <label className="ctrl" title="0 为自动适配，1–6 为固定列数">
          图表列数
          <span className="ctrl-right">
            <input
              id="colsSlider"
              type="range"
              min="0"
              max="6"
              step="1"
              value={cols === "auto" ? "0" : cols}
              onChange={(e) => onColsChange(normalizeCols(e.target.value))}
            />
            <span className="val-num" id="colsVal">{formatColsLabel(cols)}</span>
          </span>
        </label>
        <label className="ctrl">
          图表高度
          <select
            id="heightSelect"
            value={String(chartHeight)}
            onChange={(e) => onChartHeightChange(parseInt(e.target.value, 10))}
          >
            <option value="210">紧凑 (210px)</option>
            <option value="250">标准 (250px)</option>
            <option value="330">宽大 (330px)</option>
          </select>
        </label>
        <label className="ctrl">
          自动刷新
          <select
            id="pollSelect"
            value={String(pollMs)}
            onChange={(e) => onPollMsChange(parseInt(e.target.value, 10))}
          >
            <option value="5000">每 5 秒</option>
            <option value="15000">每 15 秒</option>
            <option value="30000">每 30 秒</option>
            <option value="0">已暂停</option>
          </select>
        </label>
      </div>
      <span className="view-settings-sep" aria-hidden="true" />
      <div className="view-settings-group">
        <label className="ctrl">
          X 轴尺度
          <select
            id="xScaleSelect"
            value={xScale}
            onChange={(e) => onXScaleChange(e.target.value === "log" ? "log" : "linear")}
          >
            <option value="linear">线性</option>
            <option value="log">对数</option>
          </select>
        </label>
        <label className="ctrl">
          Y 轴尺度
          <select
            id="yScaleSelect"
            value={yScale}
            onChange={(e) => onYScaleChange(e.target.value === "log" ? "log" : "linear")}
          >
            <option value="linear">线性</option>
            <option value="log">对数</option>
          </select>
        </label>
      </div>
    </div>
  );
}
