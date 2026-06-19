// types/index.ts — Shared TypeScript types for MedSeg

/** Health check response from GET /health */
export interface HealthResponse {
  status: "ok";
  model_loaded: boolean;
  device: "cpu" | "cuda";
  checkpoint: string;
  checkpoint_exists: boolean;
  model_epoch: number | null;
  model_val_dice: number | null;
}

/** Single tumor class info returned in label_distribution */
export interface LabelInfo {
  count: number;
  name: "necrotic_core" | "edema" | "enhancing_tumor";
}

/** Prediction response from POST /predict */
export interface PredictResponse {
  file_id: string;
  preview_slice: string;       // base64 PNG data URL
  num_slices: number;
  all_slices: string[];        // array of base64 PNG data URLs, one per axial slice
  label_distribution: Record<string, LabelInfo>;
}

/** UI state machine for the segmentation workflow */
export type SegmentationStatus =
  | "idle"
  | "uploading"
  | "processing"
  | "complete"
  | "error";

export interface SegmentationState {
  status: SegmentationStatus;
  progress: number;                        // 0–100
  result: PredictResponse | null;
  error: string | null;
  currentSlice: number;                    // index into all_slices
  modelHealth: HealthResponse | null;
}

/** Tumor class metadata for rendering the legend */
export interface TumorClass {
  id: number;
  name: string;
  displayName: string;
  color: string;
}

export const TUMOR_CLASSES: TumorClass[] = [
  { id: 1, name: "necrotic_core",    displayName: "Necrotic Core",    color: "#dc3232" },
  { id: 2, name: "edema",            displayName: "Peritumoral Edema", color: "#f0c828" },
  { id: 3, name: "enhancing_tumor",  displayName: "Enhancing Tumor",   color: "#32cd50" },
];
