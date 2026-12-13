import React, { useRef } from "react";

interface RotaryKnobProps {
  label: string;
  value: number;
  min?: number;
  max?: number;
  step?: number;
  disabled?: boolean;
  unit?: string;
  onChange: (next: number) => void;
}

export const RotaryKnob: React.FC<RotaryKnobProps> = ({
  label,
  value,
  min = 0,
  max = 10,
  step = 0.5,
  disabled = false,
  unit = "",
  onChange,
}) => {
  const dragRef = useRef<{ startY: number; startVal: number } | null>(null);
  const clamped = Math.max(min, Math.min(max, value));
  const norm = (clamped - min) / Math.max(max - min, 1e-6);

  // 270-degree sweep from -135 deg to +135 deg
  const angle = -135 + norm * 270;
  const radius = 22;
  const cx = 28;
  const cy = 28;
  const circumference = 2 * Math.PI * radius;
  const arcLen = circumference * 0.75;
  const filledLen = arcLen * norm;

  const commit = (raw: number) => {
    const snapped = Math.round(raw / step) * step;
    onChange(Number(Math.max(min, Math.min(max, snapped)).toFixed(1)));
  };

  const onPointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    if (disabled) return;
    e.currentTarget.setPointerCapture(e.pointerId);
    dragRef.current = { startY: e.clientY, startVal: clamped };
  };

  const onPointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!dragRef.current || disabled) return;
    const dy = dragRef.current.startY - e.clientY;
    const delta = (dy / 110) * (max - min);
    commit(dragRef.current.startVal + delta);
  };

  const onPointerUp = (e: React.PointerEvent<HTMLDivElement>) => {
    if (dragRef.current) {
      e.currentTarget.releasePointerCapture(e.pointerId);
      dragRef.current = null;
    }
  };

  const onWheel = (e: React.WheelEvent<HTMLDivElement>) => {
    if (disabled) return;
    e.preventDefault();
    const dir = e.deltaY < 0 ? 1 : -1;
    commit(clamped + dir * step);
  };

  return (
    <div className={`knob-unit ${disabled ? "is-disabled" : ""}`}>
      <div
        className="knob-dial"
        role="slider"
        tabIndex={disabled ? -1 : 0}
        aria-label={label}
        aria-valuemin={min}
        aria-valuemax={max}
        aria-valuenow={clamped}
        onPointerDown={onPointerDown}
        onPointerMove={onPointerMove}
        onPointerUp={onPointerUp}
        onWheel={onWheel}
        onKeyDown={(e) => {
          if (disabled) return;
          if (e.key === "ArrowUp" || e.key === "ArrowRight") commit(clamped + step);
          if (e.key === "ArrowDown" || e.key === "ArrowLeft") commit(clamped - step);
        }}
        title="上下拖动或滚轮微调旋钮"
      >
        <svg width="56" height="56" viewBox="0 0 56 56" aria-hidden="true">
          {/* Background track */}
          <circle
            cx={cx}
            cy={cy}
            r={radius}
            fill="none"
            stroke="var(--color-border)"
            strokeWidth="3.5"
            strokeDasharray={`${arcLen} ${circumference}`}
            strokeLinecap="round"
            transform={`rotate(135 ${cx} ${cy})`}
          />
          {/* Active arc */}
          <circle
            cx={cx}
            cy={cy}
            r={radius}
            fill="none"
            stroke={disabled ? "var(--color-led-off)" : "var(--color-accent)"}
            strokeWidth="3.5"
            strokeDasharray={`${filledLen} ${circumference}`}
            strokeLinecap="round"
            transform={`rotate(135 ${cx} ${cy})`}
          />
          {/* Machined knob cap */}
          <circle
            cx={cx}
            cy={cy}
            r="15.5"
            fill="var(--color-paper-2)"
            stroke="var(--color-border-strong)"
            strokeWidth="1.2"
          />
          {/* Pointer line */}
          <g transform={`rotate(${angle} ${cx} ${cy})`}>
            <line
              x1={cx}
              y1={cy - 4}
              x2={cx}
              y2={cy - 13}
              stroke={disabled ? "var(--color-ink-muted)" : "var(--color-ink)"}
              strokeWidth="2.2"
              strokeLinecap="round"
            />
          </g>
        </svg>
      </div>
      <span className="knob-val mono">
        {clamped.toFixed(step < 1 ? 1 : 0)}
        {unit}
      </span>
      <span className="knob-label">{label}</span>
    </div>
  );
};
