// components/FileUpload.tsx — Drag-and-drop NIfTI file upload component
import { useCallback, useRef, useState } from "react";

interface FileUploadProps {
  onFileSelected: (file: File) => void;
  disabled?: boolean;
}

const ACCEPTED_EXTENSIONS = [".nii", ".nii.gz"];

export function FileUpload({ onFileSelected, disabled = false }: FileUploadProps) {
  const [isDragOver, setIsDragOver] = useState(false);
  const [lastFile, setLastFile] = useState<string | null>(null);
  const inputRef = useRef<HTMLInputElement>(null);

  const handleFile = useCallback(
    (file: File) => {
      const name = file.name.toLowerCase();
      const valid = ACCEPTED_EXTENSIONS.some((ext) => name.endsWith(ext));
      if (!valid) {
        alert("Please upload a valid NIfTI file (.nii or .nii.gz)");
        return;
      }
      setLastFile(file.name);
      onFileSelected(file);
    },
    [onFileSelected]
  );

  const handleDrop = useCallback(
    (e: React.DragEvent) => {
      e.preventDefault();
      setIsDragOver(false);
      if (disabled) return;
      const file = e.dataTransfer.files[0];
      if (file) handleFile(file);
    },
    [disabled, handleFile]
  );

  const handleDragOver = (e: React.DragEvent) => {
    e.preventDefault();
    if (!disabled) setIsDragOver(true);
  };

  const handleDragLeave = () => setIsDragOver(false);

  const handleClick = () => {
    if (!disabled) inputRef.current?.click();
  };

  const handleChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (file) handleFile(file);
    // Reset so same file can be re-uploaded
    e.target.value = "";
  };

  return (
    <div className="upload-card glass">
      <div
        id="dropzone"
        className={`upload-dropzone${isDragOver ? " drag-over" : ""}${disabled ? " disabled" : ""}`}
        onClick={handleClick}
        onDrop={handleDrop}
        onDragOver={handleDragOver}
        onDragLeave={handleDragLeave}
        role="button"
        aria-label="Upload NIfTI file"
        tabIndex={0}
        onKeyDown={(e) => e.key === "Enter" && handleClick()}
        style={{ cursor: disabled ? "not-allowed" : "pointer", opacity: disabled ? 0.5 : 1 }}
      >
        <span className="upload-icon" role="img" aria-label="brain scan">🧠</span>

        <h3 className="upload-title">
          {lastFile ? "Upload another scan" : "Upload MRI Volume"}
        </h3>

        <p className="upload-hint">
          {lastFile
            ? `Last file: ${lastFile}`
            : "Drag & drop your NIfTI file here, or click to browse"}
        </p>

        <div className="upload-formats">
          {ACCEPTED_EXTENSIONS.map((ext) => (
            <span key={ext} className="format-badge">{ext}</span>
          ))}
        </div>
      </div>

      <input
        ref={inputRef}
        id="file-input"
        type="file"
        accept=".nii,.nii.gz,application/gzip"
        onChange={handleChange}
        style={{ display: "none" }}
        aria-hidden="true"
      />

      <div className="info-banner" style={{ marginTop: 16 }}>
        <span>ℹ️</span>
        <span>
          Accepts 4-channel multimodal MRI volumes (T1, T1ce, T2, FLAIR) in NIfTI format.
          Typical scan size: 100–500 MB.
        </span>
      </div>
    </div>
  );
}
