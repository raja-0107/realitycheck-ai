import type { AudioWaveformPoint, DashboardDailyPoint } from '../types/analysis';

export function SparklineChart({
  values,
  stroke = '#7C3AED',
}: {
  values: number[];
  stroke?: string;
}) {
  const pts = values.length >= 2 ? values : [0, ...values, 0];
  const width = 96;
  const height = 34;
  const maxVal = Math.max(...pts, 1);

  const coords = pts.map((v, idx) => {
    const x = (idx / Math.max(1, pts.length - 1)) * (width - 4) + 2;
    const y = height - 4 - (v / maxVal) * (height - 8);
    return `${x.toFixed(1)},${y.toFixed(1)}`;
  });
  const polyline = coords.join(' ');
  const area = `2,${height - 2} ${polyline} ${width - 2},${height - 2}`;

  return (
    <svg
      viewBox={`0 0 ${width} ${height}`}
      className="w-24 h-8 shrink-0"
      aria-hidden="true"
    >
      <polygon points={area} fill={stroke} fillOpacity="0.10" />
      <polyline
        fill="none"
        stroke={stroke}
        strokeWidth="2"
        strokeLinecap="round"
        strokeLinejoin="round"
        points={polyline}
      />
    </svg>
  );
}

export function AnalyticsLineChart({
  data,
  height = 210,
}: {
  data: DashboardDailyPoint[];
  height?: number;
}) {
  if (!data || data.length === 0) {
    return (
      <div className="h-[210px] rounded-xl border border-dashed border-[#E8E5F5] bg-[#FAF9FE] flex flex-col items-center justify-center text-center px-6">
        <p className="text-sm font-medium text-slate-700">No trend history in this period yet</p>
        <p className="text-xs text-slate-500 mt-1">
          Run image, video, or audio investigations to populate daily activity counts here.
        </p>
      </div>
    );
  }

  const w = 620;
  const h = height;
  const padL = 36;
  const padR = 16;
  const padT = 16;
  const padB = 28;
  const plotW = w - padL - padR;
  const plotH = h - padT - padB;

  const seriesValues = data.flatMap((d) => [d.images, d.videos, d.audio]);
  const maxY = Math.max(4, ...seriesValues);
  const yTicks = [0, Math.round(maxY / 2), maxY];

  const buildPath = (extractor: (d: DashboardDailyPoint) => number) =>
    data.map((d, i) => {
      const x =
        data.length === 1
          ? padL + plotW / 2
          : padL + (i / (data.length - 1)) * plotW;
      const y = padT + plotH - (extractor(d) / maxY) * plotH;
      return { x, y, val: extractor(d), date: d.date };
    });

  const imgPts = buildPath((d) => d.images);
  const vidPts = buildPath((d) => d.videos);
  const audPts = buildPath((d) => d.audio);

  const toPolyline = (pts: Array<{ x: number; y: number }>) =>
    pts.map((p) => `${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(' ');

  const xLabelIndices =
    data.length <= 5
      ? data.map((_, i) => i)
      : [0, Math.floor((data.length - 1) / 2), data.length - 1];

  return (
    <div className="w-full overflow-hidden">
      <svg viewBox={`0 0 ${w} ${h}`} className="w-full h-auto" role="img" aria-label="Daily media analyses chart">
        {yTicks.map((tick) => {
          const y = padT + plotH - (tick / maxY) * plotH;
          return (
            <g key={tick}>
              <line
                x1={padL}
                y1={y}
                x2={w - padR}
                y2={y}
                stroke="#EFEFF7"
                strokeWidth="1"
              />
              <text
                x={padL - 8}
                y={y + 4}
                textAnchor="end"
                fontSize="10"
                fill="#64748B"
                className="font-mono-tabular"
              >
                {tick}
              </text>
            </g>
          );
        })}

        {imgPts.length > 1 && (
          <>
            <polyline
              fill="none"
              stroke="#7C3AED"
              strokeWidth="2.5"
              strokeLinecap="round"
              strokeLinejoin="round"
              points={toPolyline(imgPts)}
            />
            <polyline
              fill="none"
              stroke="#3B82F6"
              strokeWidth="2.5"
              strokeLinecap="round"
              strokeLinejoin="round"
              points={toPolyline(vidPts)}
            />
            <polyline
              fill="none"
              stroke="#C084FC"
              strokeWidth="2.5"
              strokeLinecap="round"
              strokeLinejoin="round"
              points={toPolyline(audPts)}
            />
          </>
        )}

        {imgPts.map((p) => (
          <circle key={`img-${p.date}`} cx={p.x} cy={p.y} r="3.5" fill="#7C3AED" stroke="#FFF" strokeWidth="1.5" />
        ))}
        {vidPts.map((p) => (
          <circle key={`vid-${p.date}`} cx={p.x} cy={p.y} r="3.5" fill="#3B82F6" stroke="#FFF" strokeWidth="1.5" />
        ))}
        {audPts.map((p) => (
          <circle key={`aud-${p.date}`} cx={p.x} cy={p.y} r="3.5" fill="#C084FC" stroke="#FFF" strokeWidth="1.5" />
        ))}

        {xLabelIndices.map((idx) => {
          const p = imgPts[idx];
          if (!p) return null;
          return (
            <text
              key={`lbl-${idx}`}
              x={p.x}
              y={h - 6}
              textAnchor="middle"
              fontSize="10"
              fill="#64748B"
              className="font-mono-tabular"
            >
              {p.date.slice(5)}
            </text>
          );
        })}
      </svg>
    </div>
  );
}

export function MediaDonutChart({
  total,
  segments,
}: {
  total: number;
  segments: Array<{ label: string; value: number; color: string }>;
}) {
  const size = 148;
  const center = size / 2;
  const radius = 52;
  const circumference = 2 * Math.PI * radius;
  const safeTotal = segments.reduce((acc, s) => acc + s.value, 0);

  let cumulativeOffset = 0;

  return (
    <div className="relative w-[148px] h-[148px] shrink-0">
      <svg viewBox={`0 0 ${size} ${size}`} className="w-full h-full -rotate-90" aria-hidden="true">
        <circle
          cx={center}
          cy={center}
          r={radius}
          fill="none"
          stroke="#EFEAFD"
          strokeWidth="18"
        />
        {safeTotal > 0 &&
          segments.map((seg) => {
            if (seg.value <= 0) return null;
            const dash = (seg.value / safeTotal) * circumference;
            const offset = -cumulativeOffset;
            cumulativeOffset += dash;
            return (
              <circle
                key={seg.label}
                cx={center}
                cy={center}
                r={radius}
                fill="none"
                stroke={seg.color}
                strokeWidth="18"
                strokeDasharray={`${dash} ${circumference - dash}`}
                strokeDashoffset={offset}
              />
            );
          })}
      </svg>
      <div className="absolute inset-0 flex flex-col items-center justify-center text-center pointer-events-none">
        <span className="text-2xl font-bold text-slate-900 font-mono-tabular leading-none">
          {total}
        </span>
        <span className="text-[11px] text-slate-500 mt-1">Total Analyses</span>
      </div>
    </div>
  );
}

export function AudioWaveformChart({ points }: { points: AudioWaveformPoint[] }) {
  if (!points || points.length === 0) {
    return (
      <div className="h-36 rounded-lg border border-dashed border-slate-200 flex items-center justify-center text-xs text-slate-500">
        No waveform envelope samples available.
      </div>
    );
  }

  const w = 720;
  const h = 150;
  const mid = h / 2;
  const step = w / points.length;
  const duration = points[points.length - 1]?.t ?? 0;

  return (
    <div className="space-y-2">
      <svg
        viewBox={`0 0 ${w} ${h}`}
        className="w-full h-36 rounded-lg bg-[#FAF9FE] border border-[#E8E5F5]"
        role="img"
        aria-label="Audio amplitude waveform envelope"
      >
        <line x1="0" y1={mid} x2={w} y2={mid} stroke="#DDD6FE" strokeWidth="1" />
        {points.map((pt, i) => {
          const x = i * step + step * 0.5;
          const yTop = mid - Math.min(1, Math.max(0, Math.abs(pt.max ?? 0))) * (mid - 10);
          const yBottom = mid + Math.min(1, Math.max(0, Math.abs(pt.min ?? 0))) * (mid - 10);
          const rmsH = Math.min(1, Math.abs(pt.rms ?? 0)) * (mid - 10);
          return (
            <g key={i}>
              <line
                x1={x}
                y1={yTop}
                x2={x}
                y2={Math.max(yTop + 2, yBottom)}
                stroke="#C4B5FD"
                strokeWidth={Math.max(1.5, step * 0.65)}
                strokeLinecap="round"
              />
              <line
                x1={x}
                y1={mid - rmsH}
                x2={x}
                y2={mid + Math.max(1, rmsH)}
                stroke="#6D28D9"
                strokeWidth={Math.max(1.5, step * 0.65)}
                strokeLinecap="round"
              />
            </g>
          );
        })}
      </svg>
      <div className="flex justify-between text-[11px] text-slate-500 font-mono-tabular">
        <span>0.00s</span>
        <span>Midpoint ({(duration / 2).toFixed(2)}s)</span>
        <span>{duration.toFixed(2)}s</span>
      </div>
    </div>
  );
}

export function MfccBarChart({ means }: { means: number[] }) {
  if (!means || means.length === 0) {
    return null;
  }
  const maxAbs = Math.max(1, ...means.map((v) => Math.abs(v)));

  return (
    <div className="space-y-2">
      <div className="flex items-end gap-1.5 h-28 pt-2">
        {means.map((val, idx) => {
          const pct = Math.max(8, Math.round((Math.abs(val) / maxAbs) * 100));
          const positive = val >= 0;
          return (
            <div key={idx} className="flex-1 min-w-0 flex flex-col items-center justify-end h-full gap-1">
              <div className="w-full flex-1 flex items-end justify-center">
                <div
                  title={`MFCC #${idx + 1}: ${val.toFixed(2)}`}
                  className={`w-full rounded-t ${
                    positive ? 'bg-purple-600' : 'bg-indigo-400'
                  }`}
                  style={{ height: `${pct}%` }}
                />
              </div>
              <span className="text-[10px] text-slate-500 font-mono-tabular">
                {idx + 1}
              </span>
            </div>
          );
        })}
      </div>
      <div className="flex justify-between text-[11px] text-slate-500">
        <span>MFCC Coefficients (1–{means.length})</span>
        <span>Purple: positive mean · Indigo: negative mean</span>
      </div>
    </div>
  );
}
