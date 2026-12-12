import type {
  AdaptiveDecision,
  CalibrateJobRequest,
  CapabilitiesResponse,
  ClassificationEnvelope,
  CompareResponse,
  FrameRole,
  HealthResponse,
  ImageCategory,
  JobCreateResponse,
  JobDeleteResponse,
  JobStatusResponse,
  MetadataResponse,
  PipelineKind,
  ProcessJobRequest,
  QualityReport,
  UploadResponse,
  ValidateResponse,
} from "./types";

const LOCAL_DEV_API_BASE = "http://127.0.0.1:8000";

function isLocalBrowserHost(): boolean {
  if (typeof window === "undefined") return false;
  const host = window.location.hostname;
  return host === "localhost" || host === "127.0.0.1" || host === "::1";
}

export function getApiBaseUrl(): string {
  const configured = process.env.NEXT_PUBLIC_API_BASE_URL?.trim();
  if (configured) return configured.replace(/\/+$/, "");
  if (process.env.NODE_ENV !== "production" || isLocalBrowserHost()) {
    return LOCAL_DEV_API_BASE;
  }
  return "";
}

function resolveApiBaseUrl(override?: string): string {
  const baseUrl = (override ?? getApiBaseUrl()).trim().replace(/\/+$/, "");
  if (!baseUrl) {
    throw new AstroClearApiError(
      "Backend API URL is not configured (NEXT_PUBLIC_API_BASE_URL is unset). Set it in Vercel environment variables or enter a backend URL in Workspace Settings.",
      0,
      true,
      "Missing NEXT_PUBLIC_API_BASE_URL",
    );
  }
  return baseUrl;
}

export class AstroClearApiError extends Error {
  status: number;
  isOffline: boolean;
  detail: string;

  constructor(message: string, status = 0, isOffline = false, detail = "") {
    super(message);
    this.name = "AstroClearApiError";
    this.status = status;
    this.isOffline = isOffline;
    this.detail = detail || message;
  }
}

async function parseErrorDetail(response: Response): Promise<string> {
  try {
    const contentType = response.headers.get("content-type") ?? "";
    if (contentType.includes("application/json")) {
      const payload = (await response.json()) as { detail?: unknown; message?: unknown };
      if (typeof payload.detail === "string") return payload.detail;
      if (Array.isArray(payload.detail)) {
        return payload.detail
          .map((item) =>
            typeof item === "object" && item !== null && "msg" in item
              ? String((item as { msg: unknown }).msg)
              : JSON.stringify(item),
          )
          .join("; ");
      }
      if (typeof payload.message === "string") return payload.message;
    }
    const text = await response.text();
    if (text) return text.slice(0, 300);
  } catch {
    // Fallback to HTTP status text below
  }
  return `HTTP ${response.status} ${response.statusText || "Request failed"}`.trim();
}

const DEFAULT_REQUEST_TIMEOUT_MS = 65_000;

async function requestJson<T>(
  path: string,
  init: RequestInit = {},
  baseUrlOverride?: string,
  timeoutMs: number = DEFAULT_REQUEST_TIMEOUT_MS,
): Promise<T> {
  const baseUrl = resolveApiBaseUrl(baseUrlOverride);
  const url = `${baseUrl}${path}`;

  const controller = !init.signal ? new AbortController() : null;
  const timerId =
    controller !== null
      ? globalThis.setTimeout(() => controller.abort(), timeoutMs)
      : null;

  let response: Response;
  try {
    response = await fetch(url, {
      ...init,
      signal: init.signal ?? controller?.signal,
      headers: {
        Accept: "application/json",
        ...(init.headers ?? {}),
      },
    });
  } catch (err) {
    const isAbort = err instanceof DOMException && err.name === "AbortError";
    const reason = isAbort
      ? `Request timed out after ${Math.round(timeoutMs / 1000)}s`
      : err instanceof Error
        ? err.message
        : "Network request failed";
    const hint = baseUrl.startsWith("https://")
      ? " If hosted on Render Free, the instance may be waking from idle sleep (~30–60s). Wait a moment and retry."
      : " Start the FastAPI server or verify NEXT_PUBLIC_API_BASE_URL.";
    throw new AstroClearApiError(
      `Backend unreachable at ${baseUrl}.${hint}`,
      0,
      true,
      reason,
    );
  } finally {
    if (timerId !== null) globalThis.clearTimeout(timerId);
  }

  if (!response.ok) {
    const detail = await parseErrorDetail(response);
    throw new AstroClearApiError(detail, response.status, false, detail);
  }

  return (await response.json()) as T;
}

export async function checkBackendHealth(
  baseUrlOverride?: string,
): Promise<HealthResponse> {
  return requestJson<HealthResponse>("/health", { method: "GET" }, baseUrlOverride);
}

export async function fetchCapabilities(
  baseUrlOverride?: string,
): Promise<CapabilitiesResponse> {
  return requestJson<CapabilitiesResponse>(
    "/api/v1/capabilities",
    { method: "GET" },
    baseUrlOverride,
  );
}

export function uploadFitsFile(
  file: File,
  role: FrameRole,
  options?: {
    ownerToken?: string | null;
    baseUrlOverride?: string;
    onProgress?: (pct: number) => void;
  },
): Promise<UploadResponse> {
  return new Promise<UploadResponse>((resolve, reject) => {
    let baseUrl: string;
    try {
      baseUrl = resolveApiBaseUrl(options?.baseUrlOverride);
    } catch (err) {
      reject(err);
      return;
    }
    const url = `${baseUrl}/api/v1/upload`;
    const formData = new FormData();
    formData.append("file", file);
    formData.append("role", role);

    const xhr = new XMLHttpRequest();
    xhr.open("POST", url, true);
    if (options?.ownerToken) {
      xhr.setRequestHeader("X-AstroClear-Token", options.ownerToken);
    }

    xhr.upload.onprogress = (event) => {
      if (event.lengthComputable && options?.onProgress) {
        const pct = Math.min(99, Math.round((event.loaded / event.total) * 100));
        options.onProgress(pct);
      }
    };

    xhr.onload = () => {
      if (xhr.status >= 200 && xhr.status < 300) {
        try {
          options?.onProgress?.(100);
          resolve(JSON.parse(xhr.responseText) as UploadResponse);
        } catch {
          reject(
            new AstroClearApiError(
              "Invalid JSON response returned from upload endpoint.",
              xhr.status,
            ),
          );
        }
        return;
      }

      let detail = `Upload failed with HTTP ${xhr.status}`;
      try {
        const parsed = JSON.parse(xhr.responseText) as { detail?: string };
        if (typeof parsed.detail === "string") detail = parsed.detail;
      } catch {
        // Keep status message
      }
      reject(new AstroClearApiError(detail, xhr.status, false, detail));
    };

    xhr.onerror = () => {
      reject(
        new AstroClearApiError(
          `Cannot reach backend at ${baseUrl} during file upload.`,
          0,
          true,
        ),
      );
    };

    xhr.send(formData);
  });
}

export async function validateUploadById(
  uploadId: string,
  ownerToken: string,
  baseUrlOverride?: string,
): Promise<ValidateResponse> {
  return requestJson<ValidateResponse>(
    `/api/v1/validate/${encodeURIComponent(uploadId)}`,
    {
      method: "POST",
      headers: {
        "X-AstroClear-Token": ownerToken,
      },
    },
    baseUrlOverride,
  );
}

export async function validateFitsFileDirect(
  file: File,
  baseUrlOverride?: string,
): Promise<ValidateResponse> {
  const formData = new FormData();
  formData.append("file", file);
  return requestJson<ValidateResponse>(
    "/api/v1/validate",
    {
      method: "POST",
      body: formData,
    },
    baseUrlOverride,
  );
}

export async function fetchUploadMetadata(
  uploadId: string,
  ownerToken: string,
  baseUrlOverride?: string,
): Promise<MetadataResponse> {
  return requestJson<MetadataResponse>(
    `/api/v1/metadata/${encodeURIComponent(uploadId)}`,
    {
      method: "GET",
      headers: {
        "X-AstroClear-Token": ownerToken,
      },
    },
    baseUrlOverride,
  );
}

export async function overrideUploadClassification(
  uploadId: string,
  classification: ImageCategory,
  ownerToken: string,
  reason?: string,
  baseUrlOverride?: string,
): Promise<ClassificationEnvelope> {
  return requestJson<ClassificationEnvelope>(
    `/api/v1/classify/${encodeURIComponent(uploadId)}/override`,
    {
      method: "PUT",
      headers: {
        "Content-Type": "application/json",
        "X-AstroClear-Token": ownerToken,
      },
      body: JSON.stringify({ classification, reason: reason ?? null }),
    },
    baseUrlOverride,
  );
}

export async function fetchUploadQuality(
  uploadId: string,
  ownerToken: string,
  refresh = false,
  baseUrlOverride?: string,
): Promise<QualityReport> {
  const qs = refresh ? "?refresh=true" : "";
  return requestJson<QualityReport>(
    `/api/v1/quality/${encodeURIComponent(uploadId)}${qs}`,
    {
      method: refresh ? "POST" : "GET",
      headers: {
        "X-AstroClear-Token": ownerToken,
      },
    },
    baseUrlOverride,
  );
}

export async function fetchAdaptiveDecision(
  uploadId: string,
  ownerToken: string,
  refresh = false,
  baseUrlOverride?: string,
): Promise<AdaptiveDecision> {
  const qs = refresh ? "?refresh=true" : "";
  return requestJson<AdaptiveDecision>(
    `/api/v1/adaptive/${encodeURIComponent(uploadId)}${qs}`,
    {
      method: refresh ? "POST" : "GET",
      headers: {
        "X-AstroClear-Token": ownerToken,
      },
    },
    baseUrlOverride,
  );
}

export async function confirmAdaptiveDecision(
  uploadId: string,
  ownerToken: string,
  payload: {
    confirm?: boolean;
    selected_pipeline?: PipelineKind | null;
    acknowledged_warnings?: boolean;
    note?: string | null;
  },
  baseUrlOverride?: string,
): Promise<AdaptiveDecision> {
  return requestJson<AdaptiveDecision>(
    `/api/v1/adaptive/${encodeURIComponent(uploadId)}/confirm`,
    {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "X-AstroClear-Token": ownerToken,
      },
      body: JSON.stringify(payload),
    },
    baseUrlOverride,
  );
}

export async function startCalibrationJob(
  payload: CalibrateJobRequest,
  ownerToken: string,
  baseUrlOverride?: string,
): Promise<JobCreateResponse> {
  return requestJson<JobCreateResponse>(
    "/api/v1/calibrate",
    {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "X-AstroClear-Token": ownerToken,
      },
      body: JSON.stringify(payload),
    },
    baseUrlOverride,
  );
}

export async function startProcessJob(
  payload: ProcessJobRequest,
  ownerToken: string,
  baseUrlOverride?: string,
): Promise<JobCreateResponse> {
  return requestJson<JobCreateResponse>(
    "/api/v1/process",
    {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "X-AstroClear-Token": ownerToken,
      },
      body: JSON.stringify(payload),
    },
    baseUrlOverride,
  );
}

export async function fetchJobStatus(
  jobId: string,
  jobToken: string,
  baseUrlOverride?: string,
): Promise<JobStatusResponse> {
  return requestJson<JobStatusResponse>(
    `/api/v1/status/${encodeURIComponent(jobId)}`,
    {
      method: "GET",
      headers: {
        "X-AstroClear-Token": jobToken,
      },
    },
    baseUrlOverride,
  );
}

export async function fetchJobCompare(
  jobId: string,
  jobToken: string,
  baseUrlOverride?: string,
): Promise<CompareResponse> {
  return requestJson<CompareResponse>(
    `/api/v1/compare/${encodeURIComponent(jobId)}`,
    {
      method: "GET",
      headers: {
        "X-AstroClear-Token": jobToken,
      },
    },
    baseUrlOverride,
  );
}

export async function fetchAuthenticatedArtifactBlob(
  jobId: string,
  artifactName: string,
  jobToken: string,
  baseUrlOverride?: string,
): Promise<Blob> {
  const baseUrl = resolveApiBaseUrl(baseUrlOverride);
  const url = `${baseUrl}/api/v1/download/${encodeURIComponent(jobId)}/${encodeURIComponent(artifactName)}`;

  let response: Response;
  try {
    response = await fetch(url, {
      method: "GET",
      headers: {
        "X-AstroClear-Token": jobToken,
      },
    });
  } catch (err) {
    const reason = err instanceof Error ? err.message : "Network error";
    throw new AstroClearApiError(
      `Backend unreachable at ${baseUrl}.`,
      0,
      true,
      reason,
    );
  }

  if (!response.ok) {
    const detail = await parseErrorDetail(response);
    throw new AstroClearApiError(detail, response.status, false, detail);
  }

  return await response.blob();
}

export async function downloadArtifactToDisk(
  jobId: string,
  artifactName: string,
  jobToken: string,
  baseUrlOverride?: string,
): Promise<void> {
  const blob = await fetchAuthenticatedArtifactBlob(
    jobId,
    artifactName,
    jobToken,
    baseUrlOverride,
  );
  const objectUrl = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = objectUrl;
  anchor.download = `${jobId}_${artifactName}`;
  document.body.appendChild(anchor);
  anchor.click();
  anchor.remove();
  window.setTimeout(() => URL.revokeObjectURL(objectUrl), 1500);
}

export async function deleteOrCancelJob(
  jobId: string,
  jobToken: string,
  baseUrlOverride?: string,
): Promise<JobDeleteResponse> {
  return requestJson<JobDeleteResponse>(
    `/api/v1/jobs/${encodeURIComponent(jobId)}`,
    {
      method: "DELETE",
      headers: {
        "X-AstroClear-Token": jobToken,
      },
    },
    baseUrlOverride,
  );
}
