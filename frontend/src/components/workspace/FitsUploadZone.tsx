"use client";

import { useRef, useState } from "react";
import { AlertCircle, CheckCircle2, FileUp, Upload } from "lucide-react";
import { cn } from "cn";
import { Badge } from "@/components/ui/badge";
import { Progress } from "@/components/ui/progress";
import type { FrameRole, SessionImageRecord } from "@/lib/types";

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
  uploadProgress: number | null;
  uploadingRole: FrameRole | null;
  uploadError: string | null;
  onDismissError: () => void;
  onUploadFile: (file: File, role: FrameRole) => Promise<void>;
  latestUploaded?: SessionImageRecord | null;
}

export function FitsUploadZone({
  backendOffline,
  uploadProgress,
  uploadingRole,
  uploadError,
  onDismissError,
  onUploadFile,
  latestUploaded,
}: FitsUploadZoneProps) {
  const [selectedRole, setSelectedRole] = useState<FrameRole>("light");
  const [dragActive, setDragActive] = useState(false);
  const inputRef = useRef<HTMLInputElement | null>(null);

  const handleFiles = (files: FileList | null) => {
    if (!files || files.length === 0) return;
    void onUploadFile(files[0], selectedRole);
  };

  return (
    <section
      aria-label="FITS upload panel"
      className="space-y-3 rounded-lg border border-border/80 bg-[#0c111c] p-4"
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h2 className="text-sm font-semibold text-slate-100">
            Upload Astronomical Frames
          </h2>
          <p className="text-xs text-slate-400">
            Supported: <code className="font-mono text-slate-300">.fits</code>,{" "}
            <code className="font-mono text-slate-300">.fit</code>,{" "}
            <code className="font-mono text-slate-300">.fts</code> — Light and
            optional Bias, Dark, Flat masters share one session token.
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
          accept=".fits,.fit,.fts"
          className="sr-only"
          id="fits-file-input"
          onChange={(e) => {
            handleFiles(e.target.files);
            e.target.value = "";
          }}
        />
        <Upload className="mb-2 size-6 text-sky-300" aria-hidden="true" />
        <p className="text-sm font-medium text-slate-200">
          Drop a{" "}
          <span className="font-mono text-sky-300 uppercase">
            {selectedRole}
          </span>{" "}
          FITS frame here, or{" "}
          <button
            type="button"
            onClick={() => inputRef.current?.click()}
            className="text-sky-300 underline underline-offset-4 hover:text-sky-200"
          >
            browse local file
          </button>
        </p>
        <p className="mt-1 text-xs text-slate-400">
          Server validates actual FITS headers, dimensions, and size limits before saving.
        </p>

        {backendOffline ? (
          <p className="mt-2 font-mono text-[11px] text-amber-300">
            Backend API is currently offline — start FastAPI locally to validate and upload files.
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

      {latestUploaded ? (
        <div className="flex flex-wrap items-center justify-between gap-2 rounded-md border border-emerald-400/25 bg-emerald-400/5 px-3 py-2 text-xs">
          <div className="flex items-center gap-2 text-slate-200">
            <CheckCircle2 className="size-4 text-emerald-400" aria-hidden="true" />
            <span className="font-mono">{latestUploaded.display_filename}</span>
            <span className="text-slate-400">
              ({formatBytes(latestUploaded.size_bytes)})
            </span>
          </div>
          <div className="flex flex-wrap items-center gap-1.5">
            <Badge variant="outline" className="border-sky-400/30 text-sky-300">
              {latestUploaded.role.toUpperCase()}
            </Badge>
            <Badge variant="outline" className="border-slate-700 font-mono text-slate-300">
              {latestUploaded.header_summary.width}×{latestUploaded.header_summary.height}
            </Badge>
            {latestUploaded.header_summary.bayerpat ? (
              <Badge variant="outline" className="border-violet-400/30 font-mono text-violet-300">
                Bayer {latestUploaded.header_summary.bayerpat}
              </Badge>
            ) : null}
          </div>
        </div>
      ) : null}
    </section>
  );
}
