// hooks/useSegmentation.ts — API interaction hook
import { useCallback, useEffect, useRef, useState } from "react";
import type {
  HealthResponse,
  PredictResponse,
  SegmentationState,
} from "../types";

const API_BASE = import.meta.env.VITE_API_URL ?? "http://localhost:8000";

const INITIAL_STATE: SegmentationState = {
  status: "idle",
  progress: 0,
  result: null,
  error: null,
  currentSlice: 0,
  modelHealth: null,
};

export function useSegmentation() {
  const [state, setState] = useState<SegmentationState>(INITIAL_STATE);
  const abortRef = useRef<AbortController | null>(null);

  // ---- Health check on mount ----
  useEffect(() => {
    const checkHealth = async () => {
      try {
        const resp = await fetch(`${API_BASE}/health`);
        if (resp.ok) {
          const data: HealthResponse = await resp.json();
          setState((s) => ({ ...s, modelHealth: data }));
        }
      } catch {
        // Backend not reachable — let the UI handle it gracefully
        setState((s) => ({ ...s, modelHealth: null }));
      }
    };
    checkHealth();
    // Poll every 30s so the badge stays current
    const interval = setInterval(checkHealth, 30_000);
    return () => clearInterval(interval);
  }, []);

  // ---- Upload & predict ----
  const predict = useCallback(async (file: File) => {
    // Cancel any in-flight request
    abortRef.current?.abort();
    abortRef.current = new AbortController();

    setState({
      ...INITIAL_STATE,
      modelHealth: state.modelHealth,
      status: "uploading",
      progress: 10,
    });

    const formData = new FormData();
    formData.append("file", file);

    try {
      // Simulate upload progress (XHR progress events not easily available with fetch)
      const uploadInterval = setInterval(() => {
        setState((s) =>
          s.status === "uploading"
            ? { ...s, progress: Math.min(s.progress + 8, 45) }
            : s
        );
      }, 150);

      const resp = await fetch(`${API_BASE}/predict`, {
        method: "POST",
        body: formData,
        signal: abortRef.current.signal,
      });

      clearInterval(uploadInterval);

      if (!resp.ok) {
        const errData = await resp.json().catch(() => ({ detail: "Unknown error" }));
        throw new Error(errData.detail ?? `HTTP ${resp.status}`);
      }

      setState((s) => ({ ...s, status: "processing", progress: 60 }));

      const data: PredictResponse = await resp.json();

      setState((s) => ({
        ...s,
        status: "complete",
        progress: 100,
        result: data,
        currentSlice: Math.floor(data.num_slices / 2), // start at middle slice
        error: null,
      }));
    } catch (err: unknown) {
      if (err instanceof Error && err.name === "AbortError") return;
      setState((s) => ({
        ...s,
        status: "error",
        progress: 0,
        error: err instanceof Error ? err.message : "Prediction failed",
      }));
    }
  }, [state.modelHealth]);

  // ---- Slice navigation ----
  const setSlice = useCallback((idx: number) => {
    setState((s) => ({ ...s, currentSlice: idx }));
  }, []);

  // ---- Reset ----
  const reset = useCallback(() => {
    abortRef.current?.abort();
    setState((s) => ({ ...INITIAL_STATE, modelHealth: s.modelHealth }));
  }, []);

  // ---- Download mask ----
  const downloadMask = useCallback(() => {
    if (!state.result) return;
    const url = `${API_BASE}/mask/${state.result.file_id}`;
    const a = document.createElement("a");
    a.href = url;
    a.download = `medseg_mask_${state.result.file_id.slice(0, 8)}.nii.gz`;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
  }, [state.result]);

  return { state, predict, setSlice, reset, downloadMask };
}
