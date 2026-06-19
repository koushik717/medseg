// components/SliceViewer.tsx — HTML Canvas MRI slice renderer with segmentation overlay
import { useEffect, useRef } from "react";
import { TUMOR_CLASSES } from "../types";

interface SliceViewerProps {
  /** Base64 PNG data URL (already rendered with overlay by the backend) */
  sliceDataUrl: string | null;
  title?: string;
  /** Whether this is showing the overlay view */
  showOverlay?: boolean;
}

export function SliceViewer({
  sliceDataUrl,
  title = "MRI Slice",
  showOverlay = false,
}: SliceViewerProps) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const imgRef = useRef<HTMLImageElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !sliceDataUrl) return;

    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const img = new Image();
    imgRef.current = img;

    img.onload = () => {
      // Set canvas to image dimensions for pixel-perfect rendering
      canvas.width = img.naturalWidth;
      canvas.height = img.naturalHeight;
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      ctx.drawImage(img, 0, 0);

      // Subtle scan-line overlay for medical display aesthetic
      ctx.fillStyle = "rgba(0, 0, 0, 0.03)";
      for (let y = 0; y < canvas.height; y += 2) {
        ctx.fillRect(0, y, canvas.width, 1);
      }
    };

    img.src = sliceDataUrl;
  }, [sliceDataUrl]);

  return (
    <div className="viewer-panel glass">
      <div className="panel-header">
        <span className="panel-title">{title}</span>
        <div style={{ display: "flex", gap: 8, alignItems: "center" }}>
          {showOverlay && (
            <span
              style={{
                fontSize: "0.7rem",
                color: "var(--color-success)",
                background: "rgba(16,185,129,0.1)",
                border: "1px solid rgba(16,185,129,0.3)",
                padding: "2px 10px",
                borderRadius: "var(--radius-full)",
                fontWeight: 600,
              }}
            >
              OVERLAY
            </span>
          )}
          <span
            style={{
              fontSize: "0.7rem",
              color: "var(--text-muted)",
              fontFamily: "var(--font-mono)",
            }}
          >
            AXIAL
          </span>
        </div>
      </div>

      <div className="panel-body">
        <div className="canvas-wrapper">
          {sliceDataUrl ? (
            <canvas
              ref={canvasRef}
              id={showOverlay ? "overlay-canvas" : "mri-canvas"}
              className="viewer-canvas"
              aria-label={showOverlay ? "Segmentation overlay" : "MRI slice"}
            />
          ) : (
            <div
              style={{
                display: "flex",
                flexDirection: "column",
                alignItems: "center",
                gap: 12,
                color: "var(--text-muted)",
                padding: 40,
              }}
            >
              <div
                style={{
                  width: 48,
                  height: 48,
                  borderRadius: "50%",
                  border: "2px dashed var(--color-border)",
                  display: "flex",
                  alignItems: "center",
                  justifyContent: "center",
                  fontSize: 24,
                }}
              >
                🔬
              </div>
              <span style={{ fontSize: "0.82rem" }}>
                {showOverlay ? "Waiting for segmentation..." : "Upload a scan to view"}
              </span>
            </div>
          )}
        </div>
      </div>

      {showOverlay && sliceDataUrl && (
        <div className="legend">
          {TUMOR_CLASSES.map((tc) => (
            <div key={tc.id} className="legend-item">
              <div
                className="legend-dot"
                style={{ backgroundColor: tc.color }}
              />
              <span>{tc.displayName}</span>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
