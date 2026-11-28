const configuredBaseUrl = import.meta.env.VITE_API_BASE_URL?.trim() ?? "";
export const API_BASE_URL = configuredBaseUrl.replace(/\/+$/, "");

export class ApiError extends Error {
  constructor(message, { status = 0, code = "api_error", requestId, details } = {}) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.code = code;
    this.requestId = requestId;
    this.details = details;
  }
}

function createRequestId() {
  if (globalThis.crypto?.randomUUID) {
    return globalThis.crypto.randomUUID();
  }
  return `web-${Date.now()}-${Math.random().toString(16).slice(2)}`;
}

async function extractError(response) {
  let payload = null;
  try {
    payload = await response.json();
  } catch {
    payload = null;
  }

  const errorEnvelope = payload?.error;
  const detail = payload?.detail;
  const message =
    errorEnvelope?.message ??
    (typeof detail === "string" ? detail : detail?.message) ??
    `Request failed with status ${response.status}.`;

  return new ApiError(message, {
    status: response.status,
    code: errorEnvelope?.code ?? detail?.code ?? `http_${response.status}`,
    requestId:
      errorEnvelope?.request_id ??
      detail?.request_id ??
      response.headers.get("X-Request-ID"),
    details: errorEnvelope?.details ?? detail,
  });
}

function apiUrl(path) {
  return `${API_BASE_URL}${path}`;
}

export async function checkBackendHealth({ signal } = {}) {
  const response = await fetch(apiUrl("/api/health"), {
    method: "GET",
    headers: { Accept: "application/json" },
    signal,
  });
  if (!response.ok) {
    throw await extractError(response);
  }
  return response.json();
}

export async function analyzeFundusImage(file, patient, { signal } = {}) {
  const formData = new FormData();
  formData.append("image", file);

  Object.entries(patient).forEach(([key, value]) => {
    const normalized = String(value ?? "").trim();
    if (normalized) {
      formData.append(key, normalized);
    }
  });

  const response = await fetch(apiUrl("/api/analyze"), {
    method: "POST",
    headers: {
      Accept: "application/json",
      "X-Request-ID": createRequestId(),
    },
    body: formData,
    signal,
  });

  if (!response.ok) {
    throw await extractError(response);
  }
  return response.json();
}

export async function generateClinicalReport(report, { signal } = {}) {
  const response = await fetch(apiUrl("/api/generate-pdf"), {
    method: "POST",
    headers: {
      Accept: "application/pdf",
      "Content-Type": "application/json",
      "X-Request-ID": createRequestId(),
    },
    body: JSON.stringify(report),
    signal,
  });

  if (!response.ok) {
    throw await extractError(response);
  }

  const blob = await response.blob();
  if (!blob.type.includes("pdf") && blob.size === 0) {
    throw new ApiError("The server returned an invalid PDF document.");
  }
  return blob;
}

export function reportFilename(analysisId) {
  const safeId = String(analysisId ?? "analysis")
    .replace(/[^A-Za-z0-9_-]/g, "")
    .slice(0, 64);
  return `glaucoma-report-${safeId || "analysis"}.pdf`;
}

export function downloadBlob(blob, filename) {
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = filename;
  anchor.rel = "noopener";
  document.body.appendChild(anchor);
  anchor.click();
  anchor.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}
