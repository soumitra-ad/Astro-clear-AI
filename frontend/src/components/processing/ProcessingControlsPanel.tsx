"use client";

import { AlertCircle, AlertTriangle, Cpu, Lock, Play, Sliders } from "lucide-react";
import { cn } from "cn";
import { Button } from "@/components/ui/button";
import { Switch } from "@/components/ui/switch";
import type { ProcessingConfigState } from "@/hooks/useAstroClearSession";
import type {
  BackgroundMethod,
  CapabilitiesResponse,
  DarkMode,
  DenoiseMode,
  SessionImageRecord,
} from "@/lib/types";

interface ProcessingControlsPanelProps {
  config: ProcessingConfigState;
  onChange: React.Dispatch<React.SetStateAction<ProcessingConfigState>>;
  capabilities: CapabilitiesResponse | null;
  images: SessionImageRecord[];
  selectedLightId: string | null;
  compatibilityWarnings: string[];
  backendOffline: boolean;
  jobSubmitError: string | null;
  isSubmittingDisabled: boolean;
  onSubmitProcess: () => void;
  onSubmitCalibrate: () => void;
}

export function ProcessingControlsPanel({
  config,
  onChange,
  capabilities,
  images,
  selectedLightId,
  compatibilityWarnings,
  backendOffline,
  jobSubmitError,
  isSubmittingDisabled,
  onSubmitProcess,
  onSubmitCalibrate,
}: ProcessingControlsPanelProps) {
  const biasFrames = images.filter((i) => i.role === "bias");
  const darkFrames = images.filter((i) => i.role === "dark");
  const flatFrames = images.filter((i) => i.role === "flat");
  const selectedLight = images.find((i) => i.upload_id === selectedLightId) ?? null;
  const isPhotographicLight = selectedLight?.pipeline_kind === "photographic";

  const tinyUnetInfo = capabilities?.denoise_modes?.tiny_unet_n2n;
  const tinyUnetAvailable =
    Boolean(tinyUnetInfo?.available) && !isPhotographicLight;
  const tinyUnetDisabledReason = isPhotographicLight
    ? "Disabled for Pipeline B (photographic JPEG/PNG/TIFF) — Tiny U-Net requires linear RGGB Bayer FITS mosaics."
    : backendOffline
      ? "Unavailable while backend is offline — checkpoint status cannot be verified."
      : tinyUnetInfo?.reason ||
        "Tiny U-Net checkpoint is not available on the backend server.";

  const denoiseOptions: {
    id: DenoiseMode;
    label: string;
    subtitle: string;
    disabled: boolean;
  }[] = [
    {
      id: "off",
      label: "Off (Recommended Default)",
      subtitle: "Keep linear calibrated & classically restored pixels unsmoothed.",
      disabled: false,
    },
    {
      id: "classical_bilateral",
      label: "Classical Bilateral",
      subtitle: "Per-Bayer-channel bilateral filter preserving point sources.",
      disabled: false,
    },
    {
      id: "tiny_unet_n2n",
      label: "Tiny U-Net AI (Optional)",
      subtitle: tinyUnetAvailable
        ? `Checkpoint ready (${tinyUnetInfo?.model_meta?.params?.toLocaleString() ?? "lightweight"} params, trained on N2N pairs).`
        : tinyUnetDisabledReason,
      disabled: !tinyUnetAvailable,
    },
  ];

  return (
    <aside
      aria-label="Processing controls"
      className="flex flex-col gap-4 rounded-lg border border-border/80 bg-[#0c111c] p-4"
    >
      <div className="flex items-center justify-between border-b border-border/70 pb-3">
        <div className="flex items-center gap-2">
          <Sliders className="size-4 text-sky-300" aria-hidden="true" />
          <h2 className="text-sm font-semibold text-slate-100">
            Pipeline Parameters
          </h2>
        </div>
        <span className="font-mono text-[11px] text-slate-400">
          {selectedLightId
            ? isPhotographicLight
              ? "Pipeline B (Photo)"
              : "Pipeline A (FITS)"
            : "No Image Selected"}
        </span>
      </div>

      {isPhotographicLight ? (
        <div
          role="note"
          className="rounded-md border border-violet-400/30 bg-violet-500/10 p-2.5 text-[11px] leading-relaxed text-violet-100"
        >
          <p className="font-semibold text-violet-200">
            Photographic Pipeline Active ({selectedLight?.detected_format})
          </p>
          <p className="mt-0.5 text-violet-200/85">
            FITS bias/dark/flat calibration does not run on photographic captures. Background
            gradient correction, trail removal, and optional Classical Bilateral remain active.
          </p>
        </div>
      ) : null}

      {/* Calibration Controls */}
      <div className="space-y-3 rounded-md border border-border/70 bg-[#090d16] p-3">
        <div className="flex items-center justify-between">
          <div>
            <p className="text-xs font-semibold text-slate-100">
              1. Calibration Engine
            </p>
            <p className="text-[11px] text-slate-400">
              Bias pedestal, thermal dark compatibility &amp; flat field (FITS only).
            </p>
          </div>
          <Switch
            checked={!isPhotographicLight && config.enableCalibration}
            disabled={isPhotographicLight}
            aria-label="Enable calibration"
            onCheckedChange={(checked) =>
              onChange((prev) => ({ ...prev, enableCalibration: Boolean(checked) }))
            }
          />
        </div>

        {config.enableCalibration ? (
          <div className="space-y-2.5 border-t border-border/60 pt-2.5 text-xs">
            <label className="flex items-center justify-between gap-2 text-slate-300">
              <span>Use default validated masters if unassigned</span>
              <input
                type="checkbox"
                checked={config.useDefaultMasters}
                onChange={(e) =>
                  onChange((prev) => ({
                    ...prev,
                    useDefaultMasters: e.target.checked,
                  }))
                }
                className="accent-sky-400"
              />
            </label>

            <label className="flex items-center justify-between gap-2 text-slate-300">
              <span>Hot-pixel repair</span>
              <input
                type="checkbox"
                checked={config.repairHotPixels}
                onChange={(e) =>
                  onChange((prev) => ({
                    ...prev,
                    repairHotPixels: e.target.checked,
                  }))
                }
                className="accent-sky-400"
              />
            </label>

            <label className="flex items-center justify-between gap-2 text-slate-300">
              <span>Strict master compatibility</span>
              <input
                type="checkbox"
                checked={config.strictCalibration}
                onChange={(e) =>
                  onChange((prev) => ({
                    ...prev,
                    strictCalibration: e.target.checked,
                  }))
                }
                className="accent-sky-400"
              />
            </label>

            <div className="space-y-1">
              <label
                htmlFor="dark-mode-select"
                className="block text-[11px] text-slate-400"
              >
                Dark / Pedestal Mode
              </label>
              <select
                id="dark-mode-select"
                value={config.darkMode}
                onChange={(e) =>
                  onChange((prev) => ({
                    ...prev,
                    darkMode: e.target.value as DarkMode,
                  }))
                }
                className="w-full rounded border border-border bg-[#0c111c] px-2.5 py-1.5 text-xs text-slate-200"
              >
                <option value="auto">Auto (Compatibility Check)</option>
                <option value="pedestal">Pedestal Only (Bias / Safe Fallback)</option>
                <option value="pixelwise">Pixelwise Thermal Master Dark</option>
                <option value="off">Dark Off (No Dark Subtraction)</option>
              </select>
            </div>

            {(biasFrames.length > 0 ||
              darkFrames.length > 0 ||
              flatFrames.length > 0) && (
              <div className="grid gap-2 pt-1">
                {biasFrames.length > 0 ? (
                  <label className="block space-y-1 text-[11px] text-slate-400">
                    <span>Session Master Bias</span>
                    <select
                      value={config.biasUploadId ?? ""}
                      onChange={(e) =>
                        onChange((prev) => ({
                          ...prev,
                          biasUploadId: e.target.value || null,
                        }))
                      }
                      className="w-full rounded border border-border bg-[#0c111c] px-2 py-1 text-xs text-slate-200"
                    >
                      <option value="">Auto / None</option>
                      {biasFrames.map((f) => (
                        <option key={f.upload_id} value={f.upload_id}>
                          {f.display_filename}
                        </option>
                      ))}
                    </select>
                  </label>
                ) : null}

                {darkFrames.length > 0 ? (
                  <label className="block space-y-1 text-[11px] text-slate-400">
                    <span>Session Master Dark</span>
                    <select
                      value={config.darkUploadId ?? ""}
                      onChange={(e) =>
                        onChange((prev) => ({
                          ...prev,
                          darkUploadId: e.target.value || null,
                        }))
                      }
                      className="w-full rounded border border-border bg-[#0c111c] px-2 py-1 text-xs text-slate-200"
                    >
                      <option value="">Auto / None</option>
                      {darkFrames.map((f) => (
                        <option key={f.upload_id} value={f.upload_id}>
                          {f.display_filename}
                        </option>
                      ))}
                    </select>
                  </label>
                ) : null}

                {flatFrames.length > 0 ? (
                  <label className="block space-y-1 text-[11px] text-slate-400">
                    <span>Session Master Flat</span>
                    <select
                      value={config.flatUploadId ?? ""}
                      onChange={(e) =>
                        onChange((prev) => ({
                          ...prev,
                          flatUploadId: e.target.value || null,
                        }))
                      }
                      className="w-full rounded border border-border bg-[#0c111c] px-2 py-1 text-xs text-slate-200"
                    >
                      <option value="">Auto / None</option>
                      {flatFrames.map((f) => (
                        <option key={f.upload_id} value={f.upload_id}>
                          {f.display_filename}
                        </option>
                      ))}
                    </select>
                  </label>
                ) : null}
              </div>
            )}
          </div>
        ) : null}
      </div>

      {/* Background Correction */}
      <div className="space-y-2.5 rounded-md border border-border/70 bg-[#090d16] p-3">
        <div className="flex items-center justify-between">
          <div>
            <p className="text-xs font-semibold text-slate-100">
              2. Background Correction
            </p>
            <p className="text-[11px] text-slate-400">
              Star &amp; nebula-masked Bayer sky modeling.
            </p>
          </div>
          <Switch
            checked={config.enableBackgroundCorrection}
            aria-label="Enable background extraction"
            onCheckedChange={(checked) =>
              onChange((prev) => ({
                ...prev,
                enableBackgroundCorrection: Boolean(checked),
              }))
            }
          />
        </div>

        {config.enableBackgroundCorrection ? (
          <div className="flex gap-1.5 pt-1" role="group" aria-label="Background surface method">
            {(["poly2", "poly3", "rbf"] as BackgroundMethod[]).map((method) => (
              <button
                key={method}
                type="button"
                onClick={() =>
                  onChange((prev) => ({ ...prev, backgroundMethod: method }))
                }
                className={cn(
                  "flex-1 rounded border px-2 py-1 font-mono text-[11px] uppercase transition-colors",
                  config.backgroundMethod === method
                    ? "border-sky-400/50 bg-sky-400/15 text-sky-200"
                    : "border-border bg-[#0c111c] text-slate-400 hover:text-slate-200",
                )}
              >
                {method}
              </button>
            ))}
          </div>
        ) : null}
      </div>

      {/* Trail Removal */}
      <div className="space-y-2.5 rounded-md border border-border/70 bg-[#090d16] p-3">
        <div className="flex items-center justify-between">
          <div>
            <p className="text-xs font-semibold text-slate-100">
              3. Satellite &amp; Trail Removal
            </p>
            <p className="text-[11px] text-slate-400">
              Collinear detection + Bayer harmonic mask repair.
            </p>
          </div>
          <Switch
            checked={config.enableTrailDetection}
            aria-label="Enable satellite trail detection"
            onCheckedChange={(checked) =>
              onChange((prev) => ({
                ...prev,
                enableTrailDetection: Boolean(checked),
                enableTrailRemoval: Boolean(checked),
              }))
            }
          />
        </div>

        {config.enableTrailDetection ? (
          <div className="space-y-2 border-t border-border/60 pt-2 text-xs">
            <label className="flex items-center justify-between gap-2 text-slate-300">
              <span>Harmonically inpaint detected trails</span>
              <input
                type="checkbox"
                checked={config.enableTrailRemoval}
                onChange={(e) =>
                  onChange((prev) => ({
                    ...prev,
                    enableTrailRemoval: e.target.checked,
                  }))
                }
                className="accent-sky-400"
              />
            </label>
            <label className="flex items-center justify-between gap-2 text-slate-300">
              <span>Ridge SNR threshold (σ)</span>
              <input
                type="number"
                min={2}
                max={10}
                step={0.1}
                value={config.trailSnrThresh}
                onChange={(e) =>
                  onChange((prev) => ({
                    ...prev,
                    trailSnrThresh: Math.max(2, Math.min(10, Number(e.target.value) || 3.8)),
                  }))
                }
                className="w-20 rounded border border-border bg-[#0c111c] px-2 py-1 text-right font-mono text-xs text-slate-200"
              />
            </label>
          </div>
        ) : null}
      </div>

      {/* Denoising Selector */}
      <div className="space-y-2.5 rounded-md border border-border/70 bg-[#090d16] p-3">
        <div className="flex items-center justify-between">
          <div className="flex items-center gap-1.5">
            <Cpu className="size-3.5 text-violet-300" aria-hidden="true" />
            <p className="text-xs font-semibold text-slate-100">
              4. Denoising (Optional)
            </p>
          </div>
          <span className="font-mono text-[10px] text-slate-400">
            Default: OFF
          </span>
        </div>

        <div className="space-y-2" role="radiogroup" aria-label="Denoising mode">
          {denoiseOptions.map((option) => {
            const selected = config.denoiseMode === option.id;
            return (
              <button
                key={option.id}
                type="button"
                role="radio"
                aria-checked={selected}
                disabled={option.disabled}
                onClick={() =>
                  onChange((prev) => ({ ...prev, denoiseMode: option.id }))
                }
                className={cn(
                  "w-full rounded-md border p-2.5 text-left transition-colors",
                  option.disabled
                    ? "cursor-not-allowed border-border/50 bg-[#070a10] opacity-65"
                    : selected
                      ? "border-sky-400/50 bg-sky-400/12"
                      : "border-border bg-[#0c111c] hover:border-slate-600",
                )}
              >
                <div className="flex items-center justify-between gap-2">
                  <span className="text-xs font-medium text-slate-100">
                    {option.label}
                  </span>
                  {option.disabled ? (
                    <Lock className="size-3.5 text-amber-300" aria-hidden="true" />
                  ) : selected ? (
                    <span className="font-mono text-[10px] text-sky-300">
                      SELECTED
                    </span>
                  ) : null}
                </div>
                <p className="mt-1 text-[11px] leading-relaxed text-slate-400">
                  {option.subtitle}
                </p>
              </button>
            );
          })}
        </div>

        <p
          role="note"
          className={cn(
            "rounded border px-2.5 py-2 text-[11px] leading-relaxed",
            config.denoiseMode !== "off"
              ? "border-amber-400/35 bg-amber-400/10 text-amber-100"
              : "border-border/60 bg-[#0c111c] text-slate-400",
          )}
        >
          Photometric notice: Optional denoising may alter faint-source photometry and smooth
          extended astronomical structures. Keep <span className="font-mono">Off</span> when strict
          quantitative photometry is required.
        </p>
      </div>

      {compatibilityWarnings.length > 0 ? (
        <div
          role="status"
          className="space-y-1.5 rounded-md border border-amber-400/30 bg-amber-400/8 p-2.5 text-xs text-amber-200"
        >
          <p className="flex items-center gap-1.5 font-semibold text-amber-300">
            <AlertTriangle className="size-3.5 shrink-0" aria-hidden="true" />
            Calibration Compatibility Warnings
          </p>
          <ul className="list-disc space-y-1 pl-4 text-[11px] text-amber-100/90">
            {compatibilityWarnings.map((warning) => (
              <li key={warning}>{warning}</li>
            ))}
          </ul>
        </div>
      ) : null}

      {jobSubmitError ? (
        <div
          role="alert"
          className="flex items-start gap-2 rounded-md border border-red-400/35 bg-red-500/10 p-2.5 text-xs text-red-200"
        >
          <AlertCircle className="mt-0.5 size-4 shrink-0 text-red-400" aria-hidden="true" />
          <p>{jobSubmitError}</p>
        </div>
      ) : null}

      <div className="flex flex-col gap-2 pt-1">
        <Button
          type="button"
          disabled={!selectedLightId || backendOffline || isSubmittingDisabled}
          onClick={onSubmitProcess}
          className="h-10 w-full bg-sky-400 font-semibold text-slate-950 hover:bg-sky-300 disabled:opacity-50"
        >
          <Play className="mr-1.5 size-4" aria-hidden="true" />
          Run Full Pipeline
        </Button>
        <Button
          type="button"
          variant="outline"
          disabled={
            !selectedLightId ||
            backendOffline ||
            isSubmittingDisabled ||
            isPhotographicLight
          }
          onClick={onSubmitCalibrate}
          className="h-9 w-full border-slate-700 bg-slate-900/60 text-xs text-slate-200 hover:bg-slate-800 disabled:opacity-50"
        >
          Calibrate Only (FITS)
        </Button>
      </div>
    </aside>
  );
}
