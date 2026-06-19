// components/SliceSlider.tsx — Z-axis slice navigation slider
interface SliceSliderProps {
  currentSlice: number;
  numSlices: number;
  onChange: (slice: number) => void;
}

export function SliceSlider({ currentSlice, numSlices, onChange }: SliceSliderProps) {
  if (numSlices === 0) return null;

  return (
    <div className="slice-slider-container">
      <div className="slice-info">
        <span>Axial Slice</span>
        <span className="slice-count">
          {currentSlice + 1} / {numSlices}
        </span>
      </div>

      <input
        id="slice-slider"
        type="range"
        className="slice-input"
        min={0}
        max={numSlices - 1}
        value={currentSlice}
        onChange={(e) => onChange(Number(e.target.value))}
        aria-label={`Slice ${currentSlice + 1} of ${numSlices}`}
      />

      <div
        style={{
          display: "flex",
          justifyContent: "space-between",
          marginTop: 6,
          fontSize: "0.7rem",
          color: "var(--text-muted)",
        }}
      >
        <span>Superior</span>
        <span>Inferior</span>
      </div>
    </div>
  );
}
