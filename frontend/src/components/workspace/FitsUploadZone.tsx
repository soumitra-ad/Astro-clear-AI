"use client";

import { useRef, useState } from "react";
import {
  AlertCircle,
  CheckCircle2,
  FileUp,
  RefreshCw,
  Trash2,
  Upload,
} from "lucide-react";
import { cn } from "cn";
import { Badge } from "@/components/ui/badge";
import { Progress } from "@/components/ui/progress";
import type { BackendLimits, FrameRole, SessionImageRecord } from "@/lib/types";

const ROLES: { value: FrameRole; label: string; hint: string }[] = [
  { value: "light", label: "Light", hint: "Science target frame" },
  { value: "bias", label: "Bias", hint: "Zero-exposure readout pedestal" },
  { value: "dark", label: "Dark", hint: "Matched thermal dark frame" },
  { value: "flat", label: "Flat", hint: "Optical vignetting / illumination" },
];

export function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KiB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MiB`;
}

interface FitsUploadZoneProps {
  backendOffline: boolean;
  limits?: BackendLimits;
  uploadProgress: number | null;
  uploadingRole: FrameRole | null;
  uploadError: string | null;
  onDismissError: () => void;
  onUploadFile: (file: File, role: FrameRole) => Promise<void>;
  onUploadFiles?: (files: File[], role: FrameRole) => Promise<void>;
  sessionSlots: {
    light: SessionImageRecord | null;
    bias: SessionImageRecord | null;
    dark: SessionImageRecord | null;
    flat: SessionImageRecord | null;
  };
  onRevalidateUpload: (uploadId: string) => Promise<void>;
  onRemoveUpload: (uploadId: string) => void;
}

export function FitsUploadZone({
  backendOffline,
  limits,
  uploadProgress,
  uploadingRole,
  uploadError,
  onDismissError,
  onUploadFile,
  onUploadFiles,
  sessionSlots,
  onRevalidateUpload,
  onRemoveUpload,
}: FitsUploadZoneProps) {
  const [selectedRole, setSelectedRole] = useState<FrameRole>("light");
  const [dragActive, setDragActive] = useState(false);
  const inputRef = useRef<HTMLInputElement | null>(null);
  const replaceRoleRef = useRef<FrameRole | null>(null);

  const maxFiles = limits?.max_files_per_job ?? 2;
  const maxUploadMb = limits?.max_upload_mb ?? 64;
  const maxCombinedMb = limits?.max_combined_upload_mb ?? 64;
  const maxDailyJobs = limits?.max_daily_jobs_per_user ?? 5;

  const handleFiles = (files: FileList | null) => {
    if (!files || files.length === 0) return;
    const roleToUpload = replaceRoleRef.current ?? selectedRole;
    replaceRoleRef.current = null;
    const list = Array.from(files);
    if (onUploadFiles) {
      void onUploadFiles(list, roleToUpload);
    } else {
      void onUploadFile(list[0], roleToUpload);
    }
  };

  const triggerReplace = (role: FrameRole) => {
    setSelectedRole(role);
    replaceRoleRef.current = role;
    inputRef.current?.click();
  };

  const assignedEntries = ROLES.map((r) => ({
    roleMeta: r,
    record: sessionSlots[r.value],
  })).filter((entry) => entry.record !== null);

  return (
    <section
      aria-label="FITS upload panel"
      className="space-y-3 rounded-lg border border-border/80 bg-[#0c111c] p-4"
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h2 className="text-sm font-semibold text-slate-100">
            Upload Astronomical Images
          </h2>
          <p className="text-xs text-slate-400">
            Verified formats: <code className="font-mono text-slate-300">.fits/.fit/.fts</code>{" "}
            (Pipeline A), <code className="font-mono text-slate-300">.tif/.tiff</code>,{" "}
            <code className="font-mono text-slate-300">.jpg/.jpeg</code>,{" "}
            <code className="font-mono text-slate-300">.png</code> (Pipeline B).
          </p>
          <p className="mt-0.5 font-mono text-[11px] text-slate-500">
            Free-tier limits: max {maxFiles} files/job · {maxUploadMb} MB file / {maxCombinedMb} MB
            combined · 1 active job · {maxDailyJobs} jobs/UTC day. (HEIC &amp; DNG disabled)
          </p>
        </div>

        <div className="flex flex-wrap gap-1.5" role="group" aria-label="Frame role">
          {ROLES.map((role) => (
            <button
              key={role.value}
              type="button"
              onClick={() => setSelectedRole(role.value)}
              title={role.hint}
              className={cn(
                "rounded-md border px-2.5 py-1 text-xs font-medium transition-colors",
                selectedRole === role.value
                  ? "border-sky-400/50 bg-sky-400/15 text-sky-200"
                  : "border-border bg-secondary/40 text-slate-300 hover:bg-secondary",
              )}
            >
              {role.label}
            </button>
          ))}
        </div>
      </div>

      <div
        onDragOver={(e) => {
          e.preventDefault();
          setDragActive(true);
        }}
        onDragLeave={() => setDragActive(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDragActive(false);
          handleFiles(e.dataTransfer.files);
        }}
        className={cn(
          "flex flex-col items-center justify-center rounded-lg border border-dashed px-4 py-6 text-center transition-colors",
          dragActive
            ? "border-sky-400 bg-sky-400/10"
            : "border-slate-700 bg-[#090d16]/70 hover:border-slate-500",
        )}
      >
        <input
          ref={inputRef}
          type="file"
          multiple
          accept=".fits,.fit,.fts,.tif,.tiff,.jpg,.jpeg,.png"
          className="sr-only"
          id="fits-file-input"
          onChange={(e) => {
            handleFiles(e.target.files);
            e.target.value = "";
          }}
        />
        <Upload className="mb-2 size-6 text-sky-300" aria-hidden="true" />
        <p className="text-sm font-medium text-slate-200">
          Drop up to {maxFiles}{" "}
          <span className="font-mono text-sky-300 uppercase">
            {selectedRole}
          </span>{" "}
          images (.fits/.tiff/.jpg/.png) here, or{" "}
          <button
            type="button"
            onClick={() => {
              replaceRoleRef.current = selectedRole;
              inputRef.current?.click();
            }}
            className="text-sky-300 underline underline-offset-4 hover:text-sky-200"
          >
            browse local files
          </button>
        </p>
        <p className="mt-1 text-xs text-slate-400">
          Preflight inspects binary signatures, dimensions, decompression bombs, and RAM budget before processing.
        </p>

        {backendOffline ? (
          <p className="mt-2 font-mono text-[11px] text-amber-300">
            Backend API is currently offline — verify NEXT_PUBLIC_API_BASE_URL or connect a FastAPI server in Settings to validate and upload files.
          </p>
        ) : null}
      </div>

      {uploadProgress !== null && uploadingRole ? (
        <div className="space-y-1.5 rounded-md border border-sky-400/25 bg-sky-400/5 p-3">
          <div className="flex items-center justify-between text-xs">
            <span className="inline-flex items-center gap-1.5 text-sky-200">
              <FileUp className="size-3.5" aria-hidden="true" />
              Uploading {uploadingRole.toUpperCase()} frame…
            </span>
            <span className="font-mono text-sky-300">{uploadProgress}%</span>
          </div>
          <Progress value={uploadProgress} />
        </div>
      ) : null}

      {uploadError ? (
        <div
          role="alert"
          className="flex items-start justify-between gap-3 rounded-md border border-red-400/35 bg-red-500/10 p-3 text-xs text-red-200"
        >
          <div className="flex items-start gap-2">
            <AlertCircle className="mt-0.5 size-4 shrink-0 text-red-400" aria-hidden="true" />
            <div>
              <p className="font-semibold">Validation / Upload Rejected</p>
              <p className="mt-0.5 text-red-200/90">{uploadError}</p>
            </div>
          </div>
          <button
            type="button"
            onClick={onDismissError}
            className="text-red-300 underline hover:text-red-100"
          >
            Dismiss
          </button>
        </div>
      ) : null}

      {assignedEntries.length > 0 ? (
        <div className="grid gap-2 sm:grid-cols-2">
          {assignedEntries.map(({ roleMeta, record }) => {
            if (!record) return null;
            const isExpired = record.validation_state === "expired";
            return (
              <div
                key={`${roleMeta.value}-${record.upload_id}`}
                className={cn(
                  "flex flex-col justify-between gap-2 rounded-md border px-3 py-2 text-xs",
                  isExpired
                    ? "border-amber-400/35 bg-amber-400/5"
                    : "border-emerald-400/25 bg-emerald-400/5",
                )}
              >
                <div className="flex items-center justify-between gap-2">
                  <div className="flex min-w-0 items-center gap-2 text-slate-200">
                    <CheckCircle2
                      className={cn(
                        "size-4 shrink-0",
                        isExpired ? "text-amber-300" : "text-emerald-400",
                      )}
                      aria-hidden="true"
                    />
                    <span className="truncate font-mono">
                      {record.display_filename}
                    </span>
                    <span className="shrink-0 text-slate-400">
                      ({formatBytes(record.size_bytes)})
                    </span>
                  </div>
                  <div className="flex items-center gap-1.5">
                    <Badge
                      variant="outline"
                      className="shrink-0 border-violet-400/30 font-mono text-[10px] text-violet-300"
                    >
                      {record.detected_format}
                    </Badge>
                    <Badge
                      variant="outline"
                      className="shrink-0 border-sky-400/30 text-sky-300"
                    >
                      {roleMeta.label.toUpperCase()}
                    </Badge>
                  </div>
                </div>

                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex flex-wrap items-center gap-1.5 font-mono text-[11px] text-slate-400">
                    <span>
                      {record.header_summary.width}×{record.header_summary.height}
                    </span>
                    <span className="text-slate-500">
                      ·{" "}
                      {record.pipeline_kind === "photographic"
                        ? "Photo"
                        : "FITS"}
                    </span>
                    {record.header_summary.bayerpat ? (
                      <span className="text-violet-300">
                        · {record.header_summary.bayerpat}
                      </span>
                    ) : record.header_summary.bit_depth ? (
                      <span className="text-violet-300">
                        · {record.header_summary.bit_depth}-bit
                      </span>
                    ) : null}
                    {record.header_summary.exptime_s !== null ? (
                      <span>· {record.header_summary.exptime_s}s</span>
                    ) : null}
                    {record.header_summary.ccd_temp_c !== null ? (
                      <span>· {record.header_summary.ccd_temp_c}°C</span>
                    ) : record.header_summary.icc_profile_present ? (
                      <span>· ICC</span>
                    ) : null}
                    {record.header_summary.orientation_corrected ? (
                      <span className="text-emerald-300">· EXIF upright</span>
                    ) : null}
                  </div>

                  <div className="flex items-center gap-1.5">
                    <button
                      type="button"
                      onClick={() => void onRevalidateUpload(record.upload_id)}
                      disabled={backendOffline}
                      aria-label={`Re-validate ${roleMeta.label} file`}
                      className="inline-flex items-center gap-1 rounded border border-slate-700 bg-slate-900 px-1.5 py-0.5 text-[11px] text-slate-200 hover:bg-slate-800 disabled:opacity-50"
                    >
                      <RefreshCw
                        className={cn(
                          "size-3",
                          record.validation_state === "revalidating" &&
                            "animate-spin",
                        )}
                        aria-hidden="true"
                      />
                      Validate
                    </button>
                    <button
                      type="button"
                      onClick={() => triggerReplace(roleMeta.value)}
                      className="rounded border border-slate-700 bg-slate-900 px-1.5 py-0.5 text-[11px] text-sky-300 hover:bg-slate-800"
                    >
                      Replace
                    </button>
                    <button
                      type="button"
                      onClick={() => onRemoveUpload(record.upload_id)}
                      aria-label={`Remove ${roleMeta.label} file`}
                      className="inline-flex items-center gap-0.5 rounded border border-red-400/30 bg-red-500/10 px-1.5 py-0.5 text-[11px] text-red-200 hover:bg-red-500/20"
                    >
                      <Trash2 className="size-3" aria-hidden="true" />
                      Remove
                    </button>
                  </div>
                </div>
              </div>
            );
          })}
        </div>
      ) : null}
    </section>
  );
}
