"use client";

// Charts drawn inside answers from a ```chart JSON fence:
//   {"type": "bar" | "line" | "pie", "title": "...", "unit": "$", "xLabel": "...", "yLabel": "...",
//    "data": [{"label": "...", "value": 123}, ...]}
// One series per chart. Columns and bars grow from a zero baseline against a value axis with
// round ticks and hairline gridlines; every mark has a hover and keyboard tooltip, and the
// numbers are always one click away in a table.

import { useCallback, useEffect, useMemo, useRef, useState, type KeyboardEvent } from "react";
import { HStack, VStack } from "@astryxdesign/core/Layout";
import { Text } from "@astryxdesign/core/Text";
import { Card } from "@astryxdesign/core/Card";
import { Button } from "@astryxdesign/core/Button";
import { Table } from "@astryxdesign/core/Table";

export type ChartPoint = { label: string; value: number };
export type ChartSpec = {
  type: "bar" | "line" | "pie";
  title?: string;
  unit?: string;
  xLabel?: string;
  yLabel?: string;
  data: ChartPoint[];
};

// Categorical order for pie slices, validated together (light surface): lightness band, chroma,
// colour-blind and normal-vision separation of neighbours, and contrast all pass. Never cycled:
// a seventh part and beyond fold into "Other".
const SLICE_COLORS = ["blue", "orange", "teal", "purple", "pink", "green"].map(
  (name) => `var(--color-data-categorical-${name})`,
);
const SERIES = SLICE_COLORS[0];
const SURFACE = "var(--color-background-card)";
const GRID = "var(--color-border)";
const BASELINE = "var(--color-border-emphasized)";
const INK = "var(--color-text-primary)";
const INK_SOFT = "var(--color-text-secondary)";
const FONT_SIZE = 11;
const BAR_MAX = 24;

export function parseChart(code: string): ChartSpec | null {
  try {
    const spec = JSON.parse(code);
    const data: ChartPoint[] = Array.isArray(spec?.data)
      ? spec.data
          .map((item: { label?: unknown; value?: unknown }) => ({
            label: String(item?.label ?? "").trim(),
            value: typeof item?.value === "number" ? item.value : Number(String(item?.value ?? "").replace(/[^\d.-]/g, "")),
          }))
          .filter((item: ChartPoint) => item.label && Number.isFinite(item.value))
      : [];
    if (!data.length) return null;
    let type: ChartSpec["type"] = spec.type === "pie" || spec.type === "line" ? spec.type : "bar";
    // A pie of negative or all-zero parts says nothing, and a two-slice pie is better read as bars.
    if (type === "pie" && (data.some((item) => item.value < 0) || !data.some((item) => item.value > 0) || data.length < 3)) {
      type = "bar";
    }
    const text = (value: unknown) => (value ? String(value).trim().slice(0, 80) : undefined);
    return { type, title: text(spec.title), unit: text(spec.unit), xLabel: text(spec.xLabel), yLabel: text(spec.yLabel), data };
  } catch {
    return null;
  }
}

const isCurrency = (unit?: string) => !!unit && /^[$€£₹¥]$/.test(unit);

/** A value in full: "$15,750", "12%", "3.5 days". */
export function formatValue(value: number, unit?: string) {
  const number = Math.abs(value).toLocaleString(undefined, { maximumFractionDigits: 2 });
  const sign = value < 0 ? "-" : "";
  if (isCurrency(unit)) return `${sign}${unit}${number}`;
  if (unit === "%") return `${sign}${number}%`;
  return unit ? `${sign}${number} ${unit}` : `${sign}${number}`;
}

/** An axis tick: in full under 10,000, compact on an axis that reaches it ("$20K"). */
function formatTick(value: number, unit: string | undefined, compact: boolean) {
  if (!compact || value === 0) return formatValue(value, unit);
  const abs = Math.abs(value);
  const short = abs >= 1e9 ? `${+(abs / 1e9).toFixed(1)}B` : abs >= 1e6 ? `${+(abs / 1e6).toFixed(1)}M` : `${+(abs / 1e3).toFixed(1)}K`;
  const sign = value < 0 ? "-" : "";
  if (isCurrency(unit)) return `${sign}${unit}${short}`;
  if (unit === "%") return `${sign}${short}%`;
  return `${sign}${short}`;
}

/** Round tick values covering [min, max], about `count` of them, always including zero. */
function niceTicks(min: number, max: number, count = 5) {
  const lo = Math.min(0, min);
  const hi = Math.max(0, max);
  const span = hi - lo || Math.abs(hi) || 1;
  const rough = span / count;
  const power = 10 ** Math.floor(Math.log10(rough));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * power).find((s) => s >= rough) ?? 10 * power;
  const start = Math.floor(lo / step) * step;
  const end = Math.ceil(hi / step) * step;
  const ticks: number[] = [];
  for (let v = start; v <= end + step / 2; v += step) ticks.push(Math.round(v / step) * step);
  return ticks;
}

let measureContext: CanvasRenderingContext2D | null = null;
function textWidth(text: string, weight = 400) {
  if (typeof document === "undefined") return text.length * 6;
  measureContext ??= document.createElement("canvas").getContext("2d");
  if (!measureContext) return text.length * 6;
  measureContext.font = `${weight} ${FONT_SIZE}px ${getComputedStyle(document.body).fontFamily}`;
  return measureContext.measureText(text).width;
}

/** Up to `maxLines` lines that fit `width`; the last one ends in "…" when the label is longer. */
function wrapLabel(label: string, width: number, maxLines = 2) {
  const words = label.split(/\s+/);
  const lines: string[] = [];
  let line = "";
  for (const word of words) {
    const next = line ? `${line} ${word}` : word;
    if (textWidth(next) <= width || !line) {
      line = next;
    } else {
      lines.push(line);
      line = word;
    }
  }
  if (line) lines.push(line);
  if (lines.length <= maxLines && lines.every((l) => textWidth(l) <= width)) return lines;
  const kept = lines.slice(0, maxLines);
  let last = kept[kept.length - 1];
  while (last.length > 1 && textWidth(`${last}…`) > width) last = last.slice(0, -1);
  kept[kept.length - 1] = `${last.trimEnd()}…`;
  return kept;
}

/** The width the chart has, followed as the column resizes and when the chart comes back from the table view. */
function useWidth() {
  const [width, setWidth] = useState(0);
  const observer = useRef<ResizeObserver | null>(null);
  const ref = useCallback((element: HTMLDivElement | null) => {
    observer.current?.disconnect();
    observer.current = null;
    if (!element) return;
    observer.current = new ResizeObserver(([entry]) => {
      const next = Math.floor(entry.contentRect.width);
      if (next > 0) setWidth(next);
    });
    observer.current.observe(element);
  }, []);
  useEffect(() => () => observer.current?.disconnect(), []);
  return [ref, width] as const;
}

/** Plot height that keeps a sensible shape from a phone (140) to a wide column (200). */
const plotHeightFor = (width: number) => Math.round(Math.min(200, Math.max(140, width * 0.42)));

/** Bar path: square at the baseline, 4px rounded at the data end. */
function barPath(x: number, y: number, w: number, h: number, end: "top" | "bottom" | "right" | "left") {
  const r = Math.min(4, w / 2, h / 2);
  if (h <= 0 || w <= 0) return "";
  switch (end) {
    case "top":
      return `M${x},${y + h}V${y + r}Q${x},${y} ${x + r},${y}H${x + w - r}Q${x + w},${y} ${x + w},${y + r}V${y + h}Z`;
    case "bottom":
      return `M${x},${y}V${y + h - r}Q${x},${y + h} ${x + r},${y + h}H${x + w - r}Q${x + w},${y + h} ${x + w},${y + h - r}V${y}Z`;
    case "right":
      return `M${x},${y}H${x + w - r}Q${x + w},${y} ${x + w},${y + r}V${y + h - r}Q${x + w},${y + h} ${x + w - r},${y + h}H${x}Z`;
    case "left":
      return `M${x + w},${y}H${x + r}Q${x},${y} ${x},${y + r}V${y + h - r}Q${x},${y + h} ${x + r},${y + h}H${x + w}Z`;
  }
}

/** One readout box: the value strong, the label beneath it. Kept inside the plot. */
function ChartTooltip({ x, y, value, label, width }: { x: number; y: number; value: string; label: string; width: number }) {
  const boxWidth = Math.min(width - 8, Math.max(textWidth(value, 600), textWidth(label)) + 16);
  const left = Math.min(Math.max(4, x - boxWidth / 2), width - boxWidth - 4);
  const top = Math.max(2, y - 44);
  return (
    <g pointerEvents="none">
      <rect x={left} y={top} width={boxWidth} height={36} rx={6} fill="var(--color-background-popover)" stroke={GRID} />
      <text x={left + 8} y={top + 15} fontSize={FONT_SIZE} fontWeight={600} fill={INK}>{value}</text>
      <text x={left + 8} y={top + 29} fontSize={FONT_SIZE} fill={INK_SOFT}>{wrapLabel(label, boxWidth - 16, 1)[0]}</text>
    </g>
  );
}

const arrowStep = (event: KeyboardEvent, index: number, count: number, set: (i: number) => void) => {
  if (event.key === "ArrowRight" || event.key === "ArrowDown") set(Math.min(count - 1, index + 1));
  else if (event.key === "ArrowLeft" || event.key === "ArrowUp") set(Math.max(0, index - 1));
  else return;
  event.preventDefault();
};

function ColumnChart({ spec, width }: { spec: ChartSpec; width: number }) {
  const [active, setActive] = useState<number | null>(null);
  const values = spec.data.map((d) => d.value);
  const ticks = niceTicks(Math.min(...values), Math.max(...values));
  const compact = Math.max(...ticks.map(Math.abs)) >= 10000;
  const tickText = ticks.map((t) => formatTick(t, spec.unit, compact));
  const axisTitle = spec.yLabel ? 18 : 0;
  const left = axisTitle + Math.ceil(Math.max(...tickText.map((t) => textWidth(t)))) + 10;
  const right = 8;
  const plotWidth = width - left - right;
  const band = plotWidth / spec.data.length;
  const labels = spec.data.map((d) => wrapLabel(d.label, band - 8));
  const labelLines = Math.max(...labels.map((l) => l.length));
  const top = 22;
  const plotHeight = plotHeightFor(width);
  const bottom = 10 + labelLines * 14 + (spec.xLabel ? 22 : 0);
  const height = top + plotHeight + bottom;
  const lo = ticks[0];
  const hi = ticks[ticks.length - 1];
  const y = (v: number) => top + (1 - (v - lo) / (hi - lo || 1)) * plotHeight;
  const barWidth = Math.min(BAR_MAX, band * 0.6);
  // Label each column's value only when there are few enough to read at a glance.
  const labelValues = spec.data.length <= 6;
  return (
    <svg width={width} height={height} role="img" aria-label={spec.title || "Column chart"} style={{ display: "block", overflow: "visible" }}>
      {ticks.map((tick, i) => (
        <g key={tick}>
          <line x1={left} x2={width - right} y1={y(tick)} y2={y(tick)} stroke={tick === 0 ? BASELINE : GRID} strokeWidth={1} shapeRendering="crispEdges" />
          <text x={left - 8} y={y(tick)} textAnchor="end" dominantBaseline="central" fontSize={FONT_SIZE} fill={INK_SOFT} style={{ fontVariantNumeric: "tabular-nums" }}>
            {tickText[i]}
          </text>
        </g>
      ))}
      {spec.yLabel && (
        <text transform={`translate(12 ${top + plotHeight / 2}) rotate(-90)`} textAnchor="middle" fontSize={FONT_SIZE} fill={INK_SOFT}>
          {spec.yLabel}
        </text>
      )}
      {spec.data.map((d, i) => {
        const cx = left + band * i + band / 2;
        const y0 = y(0);
        const y1 = y(d.value);
        const isUp = d.value >= 0;
        const isDim = active !== null && active !== i;
        return (
          <g key={`${d.label}-${i}`}>
            <path
              d={barPath(cx - barWidth / 2, Math.min(y0, y1), barWidth, Math.abs(y1 - y0), isUp ? "top" : "bottom")}
              fill={SERIES}
              opacity={isDim ? 0.45 : 1}
            />
            {labelValues && active !== i && (
              <text x={cx} y={isUp ? y1 - 6 : y1 + 14} textAnchor="middle" fontSize={FONT_SIZE} fontWeight={600} fill={INK}>
                {formatValue(d.value, spec.unit)}
              </text>
            )}
            {labels[i].map((line, l) => (
              <text key={l} x={cx} y={top + plotHeight + 15 + l * 14} textAnchor="middle" fontSize={FONT_SIZE} fill={INK_SOFT}>
                {line}
              </text>
            ))}
            {/* The whole band is the hit target, not just the painted bar. */}
            <rect
              x={left + band * i}
              y={top}
              width={band}
              height={plotHeight}
              fill="transparent"
              tabIndex={0}
              aria-label={`${d.label}: ${formatValue(d.value, spec.unit)}`}
              onPointerEnter={() => setActive(i)}
              onPointerLeave={() => setActive(null)}
              onFocus={() => setActive(i)}
              onBlur={() => setActive(null)}
              style={{ outline: "none", cursor: "default" }}
            />
          </g>
        );
      })}
      {spec.xLabel && (
        <text x={left + plotWidth / 2} y={height - 4} textAnchor="middle" fontSize={FONT_SIZE} fill={INK_SOFT}>
          {spec.xLabel}
        </text>
      )}
      {active !== null && (
        <ChartTooltip
          x={left + band * active + band / 2}
          y={Math.min(y(0), y(spec.data[active].value))}
          value={formatValue(spec.data[active].value, spec.unit)}
          label={spec.data[active].label}
          width={width}
        />
      )}
    </svg>
  );
}

function BarChart({ spec, width }: { spec: ChartSpec; width: number }) {
  const [active, setActive] = useState<number | null>(null);
  const values = spec.data.map((d) => d.value);
  const ticks = niceTicks(Math.min(...values), Math.max(...values), 4);
  const compact = Math.max(...ticks.map(Math.abs)) >= 10000;
  const longest = Math.max(...spec.data.map((d) => textWidth(d.label))) + 4;
  // Names beside the bars while they fit in under 40% of the width; above each bar otherwise.
  const isStacked = longest > width * 0.4;
  const labelWidth = isStacked ? 0 : longest;
  const valueSpace = Math.max(...values.map((v) => textWidth(formatValue(v, spec.unit), 600))) + 10;
  const left = isStacked ? 0 : labelWidth + 10;
  const right = valueSpace;
  const plotWidth = width - left - right;
  const nameHeight = isStacked ? 16 : 0;
  const row = 28 + nameHeight;
  const top = 6;
  const plotHeight = row * spec.data.length;
  const height = top + plotHeight + 24 + (spec.xLabel ? 20 : 0);
  const lo = ticks[0];
  const hi = ticks[ticks.length - 1];
  const x = (v: number) => left + ((v - lo) / (hi - lo || 1)) * plotWidth;
  const barHeight = Math.min(BAR_MAX, row - nameHeight - 12);
  return (
    <svg width={width} height={height} role="img" aria-label={spec.title || "Bar chart"} style={{ display: "block", overflow: "visible" }}>
      {ticks.map((tick) => (
        <g key={tick}>
          <line x1={x(tick)} x2={x(tick)} y1={top} y2={top + plotHeight} stroke={tick === 0 ? BASELINE : GRID} strokeWidth={1} shapeRendering="crispEdges" />
          <text x={x(tick)} y={top + plotHeight + 16} textAnchor="middle" fontSize={FONT_SIZE} fill={INK_SOFT} style={{ fontVariantNumeric: "tabular-nums" }}>
            {formatTick(tick, spec.unit, compact)}
          </text>
        </g>
      ))}
      {spec.data.map((d, i) => {
        const cy = top + row * i + nameHeight + (row - nameHeight) / 2;
        const x0 = x(0);
        const x1 = x(d.value);
        const isRight = d.value >= 0;
        const [label] = wrapLabel(d.label, isStacked ? width : labelWidth, 1);
        return (
          <g key={`${d.label}-${i}`}>
            {isStacked ? (
              <text x={0} y={top + row * i + 11} fontSize={FONT_SIZE} fill={INK_SOFT}>{label}</text>
            ) : (
              <text x={labelWidth} y={cy} textAnchor="end" dominantBaseline="central" fontSize={FONT_SIZE} fill={INK_SOFT}>{label}</text>
            )}
            <path
              d={barPath(Math.min(x0, x1), cy - barHeight / 2, Math.abs(x1 - x0), barHeight, isRight ? "right" : "left")}
              fill={SERIES}
              opacity={active !== null && active !== i ? 0.45 : 1}
            />
            <text x={isRight ? x1 + 6 : x1 - 6} y={cy} textAnchor={isRight ? "start" : "end"} dominantBaseline="central" fontSize={FONT_SIZE} fontWeight={600} fill={INK}>
              {formatValue(d.value, spec.unit)}
            </text>
            <rect
              x={0}
              y={top + row * i}
              width={width}
              height={row}
              fill="transparent"
              tabIndex={0}
              aria-label={`${d.label}: ${formatValue(d.value, spec.unit)}`}
              onPointerEnter={() => setActive(i)}
              onPointerLeave={() => setActive(null)}
              onFocus={() => setActive(i)}
              onBlur={() => setActive(null)}
              style={{ outline: "none" }}
            />
          </g>
        );
      })}
      {spec.xLabel && (
        <text x={left + plotWidth / 2} y={height - 4} textAnchor="middle" fontSize={FONT_SIZE} fill={INK_SOFT}>{spec.xLabel}</text>
      )}
    </svg>
  );
}

function LineChart({ spec, width }: { spec: ChartSpec; width: number }) {
  const [active, setActive] = useState<number | null>(null);
  const values = spec.data.map((d) => d.value);
  const lowest = Math.min(...values);
  const highest = Math.max(...values);
  const ticks = niceTicks(lowest, highest);
  const compact = Math.max(...ticks.map(Math.abs)) >= 10000;
  const tickText = ticks.map((t) => formatTick(t, spec.unit, compact));
  const axisTitle = spec.yLabel ? 18 : 0;
  const left = axisTitle + Math.ceil(Math.max(...tickText.map((t) => textWidth(t)))) + 10;
  const lastValue = formatValue(values[values.length - 1], spec.unit);
  const right = Math.max(12, textWidth(lastValue, 600) / 2 + 4);
  const top = 22;
  const plotHeight = plotHeightFor(width) - 20;
  const plotWidth = width - left - right;
  const bottom = 26 + (spec.xLabel ? 20 : 0);
  const height = top + plotHeight + bottom;
  const lo = ticks[0];
  const hi = ticks[ticks.length - 1];
  const n = spec.data.length;
  const x = (i: number) => left + (n === 1 ? plotWidth / 2 : (i / (n - 1)) * plotWidth);
  const y = (v: number) => top + (1 - (v - lo) / (hi - lo || 1)) * plotHeight;
  const slot = n === 1 ? plotWidth : plotWidth / (n - 1);
  const every = Math.max(1, Math.ceil(Math.max(...spec.data.map((d) => textWidth(d.label))) / Math.max(1, slot - 8)));
  const points = spec.data.map((d, i) => `${x(i)},${y(d.value)}`).join(" ");
  const nearest = (clientX: number, svg: SVGSVGElement) => {
    const box = svg.getBoundingClientRect();
    const position = clientX - box.left;
    return Math.max(0, Math.min(n - 1, Math.round(((position - left) / (plotWidth || 1)) * (n - 1))));
  };
  return (
    <svg
      width={width}
      height={height}
      role="img"
      aria-label={spec.title || "Line chart"}
      style={{ display: "block", overflow: "visible", outline: "none" }}
      tabIndex={0}
      onPointerMove={(event) => setActive(nearest(event.clientX, event.currentTarget))}
      onPointerLeave={() => setActive(null)}
      onFocus={() => setActive((current) => current ?? n - 1)}
      onBlur={() => setActive(null)}
      onKeyDown={(event) => arrowStep(event, active ?? n - 1, n, setActive)}
    >
      {ticks.map((tick, i) => (
        <g key={tick}>
          <line x1={left} x2={width - right} y1={y(tick)} y2={y(tick)} stroke={tick === 0 ? BASELINE : GRID} strokeWidth={1} shapeRendering="crispEdges" />
          <text x={left - 8} y={y(tick)} textAnchor="end" dominantBaseline="central" fontSize={FONT_SIZE} fill={INK_SOFT} style={{ fontVariantNumeric: "tabular-nums" }}>
            {tickText[i]}
          </text>
        </g>
      ))}
      {spec.yLabel && (
        <text transform={`translate(12 ${top + plotHeight / 2}) rotate(-90)`} textAnchor="middle" fontSize={FONT_SIZE} fill={INK_SOFT}>{spec.yLabel}</text>
      )}
      {spec.data.map((d, i) =>
        i % every === 0 || i === n - 1 ? (
          <text key={`${d.label}-${i}`} x={x(i)} y={top + plotHeight + 18} textAnchor="middle" fontSize={FONT_SIZE} fill={INK_SOFT}>
            {wrapLabel(d.label, Math.max(40, slot * every - 8), 1)[0]}
          </text>
        ) : null,
      )}
      {spec.xLabel && (
        <text x={left + plotWidth / 2} y={height - 4} textAnchor="middle" fontSize={FONT_SIZE} fill={INK_SOFT}>{spec.xLabel}</text>
      )}
      <polyline points={points} fill="none" stroke={SERIES} strokeWidth={2} strokeLinejoin="round" strokeLinecap="round" />
      {active !== null && (
        <line x1={x(active)} x2={x(active)} y1={top} y2={top + plotHeight} stroke={BASELINE} strokeWidth={1} shapeRendering="crispEdges" pointerEvents="none" />
      )}
      {spec.data.map((d, i) =>
        i === n - 1 || i === active || n <= 12 ? (
          <circle key={`${d.label}-${i}`} cx={x(i)} cy={y(d.value)} r={4} fill={SERIES} stroke={SURFACE} strokeWidth={2} pointerEvents="none" />
        ) : null,
      )}
      {/* The latest value, labelled at the end of the line. */}
      <text x={x(n - 1)} y={y(values[n - 1]) - 10} textAnchor="middle" fontSize={FONT_SIZE} fontWeight={600} fill={INK} pointerEvents="none">
        {active === null ? lastValue : ""}
      </text>
      {active !== null && (
        <ChartTooltip x={x(active)} y={y(spec.data[active].value)} value={formatValue(spec.data[active].value, spec.unit)} label={spec.data[active].label} width={width} />
      )}
    </svg>
  );
}

function PieChart({ spec, width }: { spec: ChartSpec; width: number }) {
  const [active, setActive] = useState<number | null>(null);
  const parts = useMemo(() => {
    const sorted = [...spec.data].sort((a, b) => b.value - a.value);
    if (sorted.length <= SLICE_COLORS.length) return spec.data;
    const kept = sorted.slice(0, SLICE_COLORS.length - 1);
    const rest = sorted.slice(SLICE_COLORS.length - 1).reduce((sum, item) => sum + item.value, 0);
    return [...kept, { label: "Other", value: rest }];
  }, [spec.data]);
  const total = parts.reduce((sum, item) => sum + item.value, 0) || 1;
  const size = Math.min(160, Math.max(120, width * 0.4));
  const outer = size / 2 - 2;
  const inner = outer * 0.58;
  const center = size / 2;
  let angle = -Math.PI / 2;
  const arcs = parts.map((part) => {
    const sweep = (part.value / total) * Math.PI * 2;
    const start = angle;
    angle += sweep;
    return { start, end: angle, sweep };
  });
  const point = (r: number, a: number) => `${center + r * Math.cos(a)},${center + r * Math.sin(a)}`;
  const slicePath = (start: number, end: number) => {
    if (end - start >= Math.PI * 2 - 1e-6) end = start + Math.PI * 2 - 1e-4;
    const large = end - start > Math.PI ? 1 : 0;
    return `M${point(outer, start)}A${outer},${outer} 0 ${large} 1 ${point(outer, end)}L${point(inner, end)}A${inner},${inner} 0 ${large} 0 ${point(inner, start)}Z`;
  };
  const share = (value: number) => `${Math.round((value / total) * 100)}%`;
  const shown = active ?? null;
  return (
    <HStack gap={5} vAlign="center" wrap="wrap">
      <svg width={size} height={size} role="img" aria-label={spec.title || "Pie chart"} style={{ display: "block", flexShrink: 0 }}>
        {parts.map((part, i) => (
          <path
            key={`${part.label}-${i}`}
            d={slicePath(arcs[i].start, arcs[i].end)}
            fill={SLICE_COLORS[i % SLICE_COLORS.length]}
            // The surface-coloured edge is the 2px gap between touching slices.
            stroke={SURFACE}
            strokeWidth={2}
            strokeLinejoin="round"
            opacity={shown !== null && shown !== i ? 0.45 : 1}
            tabIndex={0}
            aria-label={`${part.label}: ${formatValue(part.value, spec.unit)}, ${share(part.value)}`}
            onPointerEnter={() => setActive(i)}
            onPointerLeave={() => setActive(null)}
            onFocus={() => setActive(i)}
            onBlur={() => setActive(null)}
            style={{ outline: "none" }}
          />
        ))}
        <text x={center} y={center - 4} textAnchor="middle" fontSize={15} fontWeight={600} fill={INK} pointerEvents="none">
          {shown !== null ? share(parts[shown].value) : formatValue(total, spec.unit)}
        </text>
        <text x={center} y={center + 14} textAnchor="middle" fontSize={FONT_SIZE} fill={INK_SOFT} pointerEvents="none">
          {shown !== null ? wrapLabel(parts[shown].label, inner * 1.6, 1)[0] : "Total"}
        </text>
      </svg>
      <VStack gap={2}>
        {parts.map((part, i) => (
          <HStack key={`${part.label}-${i}`} gap={2} vAlign="center">
            <svg width={10} height={10} aria-hidden style={{ flexShrink: 0 }}>
              <rect width={10} height={10} rx={2} fill={SLICE_COLORS[i % SLICE_COLORS.length]} />
            </svg>
            <Text type="supporting" weight={shown === i ? "semibold" : undefined}>{part.label}</Text>
            <Text type="supporting" color="secondary">{`${formatValue(part.value, spec.unit)} · ${share(part.value)}`}</Text>
          </HStack>
        ))}
      </VStack>
    </HStack>
  );
}

/** A chart from an answer: title, the chart sized to the column, and its numbers as a table. */
export function AnswerChart({ spec }: { spec: ChartSpec }) {
  const [ref, width] = useWidth();
  const [isTable, setIsTable] = useState(false);
  // Columns while the category names fit under them; horizontal bars when they don't.
  const band = width > 0 ? (width - 60) / spec.data.length : 0;
  const columnsFit =
    spec.data.length <= 8 && band >= 64 && spec.data.every((d) => !wrapLabel(d.label, band - 8).some((line) => line.endsWith("…")));
  const chart =
    width <= 0 ? null : spec.type === "pie" ? (
      <PieChart spec={spec} width={width} />
    ) : spec.type === "line" ? (
      <LineChart spec={spec} width={width} />
    ) : columnsFit ? (
      <ColumnChart spec={spec} width={width} />
    ) : (
      <BarChart spec={spec} width={width} />
    );
  return (
    <Card padding={3} className="vw-answer-chart">
      <VStack gap={2}>
        <Text type="supporting" weight="semibold">{spec.title || "Chart"}</Text>
        {isTable ? (
          <Table
            density="compact"
            idKey="label"
            data={spec.data.map((d, i) => ({ label: `${d.label}${spec.data.findIndex((o) => o.label === d.label) === i ? "" : ` (${i + 1})`}`, value: formatValue(d.value, spec.unit) }))}
            columns={[
              { key: "label", header: spec.xLabel || "Item" },
              { key: "value", header: spec.yLabel || "Value", align: "end" },
            ]}
          />
        ) : (
          <VStack ref={ref} width="100%">{chart}</VStack>
        )}
        <HStack>
          <Button label={isTable ? "Show chart" : "Show table"} variant="ghost" size="sm" onClick={() => setIsTable((v) => !v)} />
        </HStack>
      </VStack>
    </Card>
  );
}
