import React from "react";

interface InlineEQChartProps {
  ltasBandsDb: Record<string, number>;
}

const BANDS = [
  { key: "low_80_250", label: "低频", range: "80–250Hz" },
  { key: "low_mid_250_700", label: "低中频", range: "250–700Hz" },
  { key: "high_mid_700_2000", label: "高中频", range: "700–2kHz" },
  { key: "high_2000_5000", label: "高频", range: "2k–5kHz" },
  { key: "presence_5000_8000", label: "临场度", range: "5k–8kHz" },
];

export const InlineEQChart: React.FC<InlineEQChartProps> = ({ ltasBandsDb }) => {
  const vals = BANDS.map((b) => ltasBandsDb[b.key] ?? 0);
  const maxAbs = Math.max(12, ...vals.map((v) => Math.abs(v)));
  const zeroY = 62;
  const maxBarH = 38;

  return (
    <div className="eq-svg-card">
      <div className="eq-svg-head">
        <span>五频段 EQ 实测分布</span>
        <span className="mono eq-svg-unit">相对核心均值 (dB)</span>
      </div>
      <svg viewBox="0 0 360 152" className="eq-svg" role="img" aria-label="五频段 EQ 分布图">
        {/* Zero dB baseline */}
        <line
          x1="12"
          y1={zeroY}
          x2="348"
          y2={zeroY}
          stroke="var(--color-border-strong)"
          strokeWidth="1"
          strokeDasharray="3 3"
        />
        {BANDS.map((b, i) => {
          const val = vals[i];
          const barH = Math.max(2, (Math.abs(val) / maxAbs) * maxBarH);
          const xCenter = 42 + i * 69;
          const barW = 28;
          const y = val >= 0 ? zeroY - barH : zeroY;
          const isPositive = val >= 0;
          return (
            <g key={b.key}>
              <rect
                x={xCenter - barW / 2}
                y={y}
                width={barW}
                height={barH}
                rx="3"
                fill={isPositive ? "var(--color-accent)" : "var(--color-wave-idle)"}
                opacity={isPositive ? 0.88 : 0.72}
              />
              <text
                x={xCenter}
                y={val >= 0 ? y - 5 : y + barH + 11}
                textAnchor="middle"
                fill="var(--color-ink-secondary)"
                fontSize="9.5"
                fontFamily="var(--font-mono)"
              >
                {val >= 0 ? `+${val.toFixed(1)}` : val.toFixed(1)}
              </text>
              <text
                x={xCenter}
                y="130"
                textAnchor="middle"
                fill="var(--color-ink)"
                fontSize="10"
              >
                {b.label}
              </text>
              <text
                x={xCenter}
                y="144"
                textAnchor="middle"
                fill="var(--color-ink-muted)"
                fontSize="8.5"
                fontFamily="var(--font-mono)"
              >
                {b.range}
              </text>
            </g>
          );
        })}
      </svg>
    </div>
  );
};
