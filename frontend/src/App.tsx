// App.tsx — MedSeg main application
import "./index.css";
import { FileUpload } from "./components/FileUpload";
import { SliceSlider } from "./components/SliceSlider";
import { SliceViewer } from "./components/SliceViewer";
import { useSegmentation } from "./hooks/useSegmentation";

function App() {
  const { state, predict, setSlice, reset, downloadMask } = useSegmentation();
  const { status, progress, result, error, currentSlice, modelHealth } = state;

  const isModelLoaded = modelHealth?.model_loaded === true;
  const isBackendReachable = modelHealth !== null;
  const isBusy = status === "uploading" || status === "processing";

  const currentSliceData =
    result && result.all_slices.length > 0
      ? result.all_slices[currentSlice] ?? null
      : null;

  return (
    <>
      {/* Decorative background */}
      <div className="bg-grid" aria-hidden="true" />
      <div className="orb orb-1" aria-hidden="true" />
      <div className="orb orb-2" aria-hidden="true" />

      <div className="app-container">
        {/* ---- Header ---- */}
        <header className="app-header" role="banner">
          <div className="header-logo">
            <div className="header-logo-icon" aria-hidden="true">🧠</div>
            <div>
              <div className="header-title">MedSeg</div>
              <div className="header-subtitle">Brain Tumor Segmentation</div>
            </div>
          </div>

          <div
            id="model-status-badge"
            className={`header-badge${isModelLoaded ? "" : " offline"}`}
            title={
              !isBackendReachable
                ? "Backend not reachable"
                : isModelLoaded
                ? `Model loaded — epoch ${modelHealth.model_epoch ?? "?"}, val Dice ${modelHealth.model_val_dice?.toFixed(3) ?? "?"}`
                : "Model checkpoint not loaded"
            }
          >
            <span className="status-dot" />
            {!isBackendReachable
              ? "Backend offline"
              : isModelLoaded
              ? "Model ready"
              : "No checkpoint"}
          </div>
        </header>

        {/* ---- Main ---- */}
        <main className="main-content" role="main">
          {/* Hero */}
          {status === "idle" && (
            <section className="hero" aria-label="Introduction">
              <div className="hero-eyebrow">
                <span>⚕️</span>
                <span>3D U-Net · MONAI · PyTorch</span>
              </div>
              <h1 className="hero-title">
                Brain Tumor<br />MRI Segmentation
              </h1>
              <p className="hero-description">
                Upload a multimodal MRI volume in NIfTI format. The 3D U-Net
                model segments tumor sub-regions — necrotic core, peritumoral
                edema, and enhancing tumor — using the BraTS convention.
              </p>
            </section>
          )}

          {/* Upload (shown when idle or after an error) */}
          {(status === "idle" || status === "error") && (
            <div style={{ display: "flex", flexDirection: "column", alignItems: "center", gap: 24 }}>
              <FileUpload onFileSelected={predict} disabled={isBusy} />

              {!isModelLoaded && isBackendReachable && (
                <div className="error-box" style={{ maxWidth: 560 }}>
                  <span className="error-icon">⚠️</span>
                  <span className="error-message">
                    <strong>Model checkpoint not loaded.</strong> Run{" "}
                    <code
                      style={{
                        fontFamily: "var(--font-mono)",
                        background: "rgba(255,255,255,0.05)",
                        padding: "1px 6px",
                        borderRadius: 4,
                      }}
                    >
                      python train.py --dummy-data --epochs 5
                    </code>{" "}
                    to generate a checkpoint, then restart the API server.
                  </span>
                </div>
              )}

              {error && (
                <div className="error-box" style={{ maxWidth: 560 }}>
                  <span className="error-icon">❌</span>
                  <span className="error-message">{error}</span>
                </div>
              )}
            </div>
          )}

          {/* Uploading / Processing */}
          {isBusy && (
            <div style={{ display: "flex", flexDirection: "column", alignItems: "center" }}>
              <div className="upload-card glass" style={{ maxWidth: 560 }}>
                <div className="loading-overlay">
                  <div className="spinner" role="status" aria-label="Processing" />
                  <p className="loading-text">
                    {status === "uploading"
                      ? "Uploading MRI volume…"
                      : "Running 3D U-Net inference…"}
                  </p>
                  <p style={{ fontSize: "0.75rem", color: "var(--text-muted)" }}>
                    {status === "processing" &&
                      "SlidingWindowInferer tiling the volume into 128³ patches"}
                  </p>
                </div>

                <div className="progress-container" style={{ padding: "0 24px 24px" }}>
                  <div className="progress-label">
                    <span>{status === "uploading" ? "Uploading" : "Inferring"}</span>
                    <span>{progress}%</span>
                  </div>
                  <div className="progress-bar">
                    <div
                      className="progress-fill"
                      style={{ width: `${progress}%` }}
                      role="progressbar"
                      aria-valuenow={progress}
                      aria-valuemin={0}
                      aria-valuemax={100}
                    />
                  </div>
                </div>
              </div>
            </div>
          )}

          {/* Results */}
          {status === "complete" && result && (
            <div>
              {/* Stats row */}
              <div className="stats-grid">
                <div className="stat-card glass">
                  <div className="stat-value">{result.num_slices}</div>
                  <div className="stat-label">Axial Slices</div>
                </div>
                <div className="stat-card glass">
                  <div className="stat-value">
                    {Object.values(result.label_distribution).reduce(
                      (s, v) => s + v.count,
                      0
                    ).toLocaleString()}
                  </div>
                  <div className="stat-label">Tumor Voxels</div>
                </div>
                <div className="stat-card glass">
                  <div className="stat-value">{Object.keys(result.label_distribution).length}</div>
                  <div className="stat-label">Sub-regions Found</div>
                </div>
              </div>

              {/* Dual-panel viewer */}
              <div className="viewer-grid">
                {/* Left: MRI only */}
                <div>
                  <SliceViewer
                    sliceDataUrl={currentSliceData}
                    title="T1 — Raw MRI"
                    showOverlay={false}
                  />
                  <SliceSlider
                    currentSlice={currentSlice}
                    numSlices={result.num_slices}
                    onChange={setSlice}
                  />
                </div>

                {/* Right: MRI + segmentation overlay */}
                <div>
                  <SliceViewer
                    sliceDataUrl={currentSliceData}
                    title="Segmentation Overlay"
                    showOverlay={true}
                  />
                  <div className="download-section">
                    <div style={{ display: "flex", gap: 12 }}>
                      <button
                        id="download-mask-btn"
                        className="btn btn-primary"
                        onClick={downloadMask}
                        aria-label="Download segmentation mask as NIfTI"
                      >
                        ⬇ Download Mask (.nii.gz)
                      </button>
                      <button
                        id="new-scan-btn"
                        className="btn btn-ghost"
                        onClick={reset}
                      >
                        Upload New Scan
                      </button>
                    </div>
                  </div>
                </div>
              </div>

              {/* Label distribution table */}
              {Object.keys(result.label_distribution).length > 0 && (
                <div
                  className="glass"
                  style={{
                    marginTop: 24,
                    borderRadius: "var(--radius-lg)",
                    padding: "20px 24px",
                  }}
                >
                  <h3 style={{ fontSize: "0.85rem", color: "var(--text-secondary)", textTransform: "uppercase", letterSpacing: "0.08em", marginBottom: 16 }}>
                    Tumor Sub-region Distribution
                  </h3>
                  <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
                    {Object.entries(result.label_distribution).map(([id, info]) => {
                      const colors = ["", "#dc3232", "#f0c828", "#32cd50"];
                      const color = colors[Number(id)] ?? "#888";
                      const total = Object.values(result.label_distribution).reduce((s, v) => s + v.count, 0);
                      const pct = total > 0 ? ((info.count / total) * 100).toFixed(1) : "0.0";
                      return (
                        <div key={id}>
                          <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 6 }}>
                            <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
                              <div style={{ width: 10, height: 10, borderRadius: 3, backgroundColor: color }} />
                              <span style={{ fontSize: "0.82rem", color: "var(--text-secondary)" }}>
                                {info.name.replace(/_/g, " ").replace(/\b\w/g, (c) => c.toUpperCase())}
                              </span>
                            </div>
                            <span style={{ fontSize: "0.82rem", fontFamily: "var(--font-mono)", color: "var(--text-muted)" }}>
                              {info.count.toLocaleString()} voxels ({pct}%)
                            </span>
                          </div>
                          <div className="progress-bar">
                            <div
                              style={{
                                height: "100%",
                                width: `${pct}%`,
                                background: color,
                                borderRadius: "var(--radius-full)",
                                transition: "width 0.6s ease",
                              }}
                            />
                          </div>
                        </div>
                      );
                    })}
                  </div>
                </div>
              )}
            </div>
          )}
        </main>

        {/* ---- Footer ---- */}
        <footer className="app-footer" role="contentinfo">
          <div className="footer-links">
            <a
              href="https://github.com/Project-MONAI/MONAI"
              target="_blank"
              rel="noopener noreferrer"
              className="footer-link"
            >
              MONAI
            </a>
            <a
              href="http://medicaldecathlon.com"
              target="_blank"
              rel="noopener noreferrer"
              className="footer-link"
            >
              MSD Dataset
            </a>
            <a
              href="http://localhost:8000/docs"
              target="_blank"
              rel="noopener noreferrer"
              className="footer-link"
            >
              API Docs
            </a>
          </div>
          <p>
            MedSeg · 3D U-Net Brain Tumor Segmentation ·{" "}
            <span style={{ fontFamily: "var(--font-mono)" }}>
              Task01_BrainTumour · BraTS convention
            </span>
          </p>
        </footer>
      </div>
    </>
  );
}

export default App;
