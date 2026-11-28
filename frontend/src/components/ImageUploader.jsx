import { useRef, useState } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  FileImage,
  ImagePlus,
  ShieldAlert,
  Trash2,
  UploadCloud,
} from "lucide-react";

const MAX_FILE_SIZE = 25 * 1024 * 1024;
const ACCEPTED_MIME_TYPES = new Set([
  "image/jpeg",
  "image/jpg",
  "image/png",
  "image/tiff",
  "image/x-tiff",
]);
const ACCEPTED_EXTENSIONS = [".jpg", ".jpeg", ".png", ".tif", ".tiff"];

function formatBytes(bytes) {
  if (!Number.isFinite(bytes) || bytes <= 0) return "0 B";
  const units = ["B", "KB", "MB", "GB"];
  const exponent = Math.min(
    Math.floor(Math.log(bytes) / Math.log(1024)),
    units.length - 1,
  );
  const value = bytes / 1024 ** exponent;
  return `${value.toFixed(exponent === 0 ? 0 : 1)} ${units[exponent]}`;
}

function validateFile(file) {
  if (!file) return "Choose a fundus image to continue.";
  const extension = `.${file.name.split(".").pop()?.toLowerCase() ?? ""}`;
  if (
    !ACCEPTED_MIME_TYPES.has(file.type) &&
    !ACCEPTED_EXTENSIONS.includes(extension)
  ) {
    return "Unsupported file type. Use JPEG, PNG, or TIFF.";
  }
  if (file.size > MAX_FILE_SIZE) {
    return `The image is ${formatBytes(file.size)}. The maximum upload size is 25 MB.`;
  }
  return null;
}

function loadImageMetadata(url) {
  return new Promise((resolve) => {
    const image = new Image();
    image.onload = () =>
      resolve({ width: image.naturalWidth, height: image.naturalHeight });
    image.onerror = () => resolve(null);
    image.src = url;
  });
}

function IqaBadge({ iqa }) {
  if (!iqa) {
    return (
      <span className="inline-flex items-center gap-1.5 rounded-full border border-slate-200 bg-slate-50 px-3 py-1 text-xs font-bold text-slate-600">
        <ShieldAlert className="h-3.5 w-3.5" aria-hidden="true" />
        NOT ASSESSED
      </span>
    );
  }

  if (iqa.passed) {
    return (
      <span className="inline-flex items-center gap-1.5 rounded-full border border-emerald-200 bg-emerald-50 px-3 py-1 text-xs font-bold text-emerald-700">
        <CheckCircle2 className="h-3.5 w-3.5" aria-hidden="true" />
        IQA PASS
      </span>
    );
  }

  return (
    <span className="inline-flex items-center gap-1.5 rounded-full border border-red-200 bg-red-50 px-3 py-1 text-xs font-bold text-red-700">
      <AlertTriangle className="h-3.5 w-3.5" aria-hidden="true" />
      IQA REJECT
    </span>
  );
}

export default function ImageUploader({
  file,
  previewUrl,
  imageMetadata,
  iqa,
  disabled = false,
  onFileSelect,
  onClear,
}) {
  const inputRef = useRef(null);
  const [isDragging, setIsDragging] = useState(false);
  const [validationError, setValidationError] = useState(null);

  const selectCandidate = (candidate) => {
    const error = validateFile(candidate);
    setValidationError(error);
    if (!error) onFileSelect(candidate);
  };

  const handleInputChange = (event) => {
    selectCandidate(event.target.files?.[0]);
    event.target.value = "";
  };

  const handleDrop = (event) => {
    event.preventDefault();
    setIsDragging(false);
    if (!disabled) selectCandidate(event.dataTransfer.files?.[0]);
  };

  if (file) {
    return (
      <section className="space-y-4" aria-label="Selected fundus image">
        <div className="relative overflow-hidden rounded-2xl border border-slate-200 bg-slate-950 shadow-sm">
          <div className="aspect-[4/3] w-full">
            {previewUrl ? (
              <img
                src={previewUrl}
                alt={`Preview of ${file.name}`}
                className="h-full w-full object-contain"
              />
            ) : (
              <div className="flex h-full flex-col items-center justify-center gap-3 text-slate-300">
                <FileImage className="h-10 w-10" aria-hidden="true" />
                <span className="text-sm">Preview unavailable for this format</span>
              </div>
            )}
          </div>
          <div className="absolute inset-x-0 bottom-0 flex items-center justify-between gap-3 bg-slate-950/85 px-4 py-3 text-white backdrop-blur">
            <div className="min-w-0">
              <p className="truncate text-sm font-semibold">{file.name}</p>
              <p className="mt-0.5 text-xs text-slate-300">
                {formatBytes(file.size)}
                {imageMetadata
                  ? ` · ${imageMetadata.width} × ${imageMetadata.height} px`
                  : ""}
              </p>
            </div>
            <button
              type="button"
              disabled={disabled}
              onClick={onClear}
              className="rounded-lg p-2 text-slate-300 transition hover:bg-white/10 hover:text-white focus:outline-none focus:ring-2 focus:ring-white/70 disabled:opacity-50"
              aria-label="Remove selected image"
            >
              <Trash2 className="h-4 w-4" aria-hidden="true" />
            </button>
          </div>
        </div>

        <div className="flex items-center justify-between gap-3">
          <IqaBadge iqa={iqa} />
          <button
            type="button"
            disabled={disabled}
            className="text-xs font-semibold text-blue-700 hover:text-blue-800 hover:underline disabled:opacity-50"
            onClick={() => inputRef.current?.click()}
          >
            Replace image
          </button>
        </div>

        {iqa && !iqa.passed && (
          <div className="rounded-2xl border border-red-200 bg-red-50 p-4" role="alert">
            <p className="text-sm font-bold text-red-900">Retake image required</p>
            <ul className="mt-2 list-disc space-y-1 pl-5 text-xs leading-5 text-red-800">
              {iqa.rejection_reasons.map((reason) => (
                <li key={reason}>{reason}</li>
              ))}
            </ul>
          </div>
        )}
      </section>
    );
  }

  return (
    <section className="space-y-3">
      <div
        onDragEnter={(event) => {
          event.preventDefault();
          if (!disabled) setIsDragging(true);
        }}
        onDragOver={(event) => event.preventDefault()}
        onDragLeave={(event) => {
          event.preventDefault();
          if (event.currentTarget === event.target) setIsDragging(false);
        }}
        onDrop={handleDrop}
        className={`relative rounded-2xl border-2 border-dashed px-5 py-8 text-center transition ${
          isDragging
            ? "border-blue-500 bg-blue-50"
            : "border-slate-300 bg-slate-50 hover:border-blue-400 hover:bg-blue-50/50"
        } ${disabled ? "cursor-not-allowed opacity-60" : "cursor-pointer"}`}
        onClick={() => !disabled && inputRef.current?.click()}
        onKeyDown={(event) => {
          if ((event.key === "Enter" || event.key === " ") && !disabled) {
            event.preventDefault();
            inputRef.current?.click();
          }
        }}
        role="button"
        tabIndex={disabled ? -1 : 0}
        aria-label="Upload a fundus image"
      >
        <input
          ref={inputRef}
          type="file"
          className="sr-only"
          accept=".jpg,.jpeg,.png,.tif,.tiff,image/jpeg,image/png,image/tiff"
          onChange={handleInputChange}
          disabled={disabled}
        />
        <span className="mx-auto flex h-12 w-12 items-center justify-center rounded-2xl bg-blue-100 text-blue-700">
          {isDragging ? (
            <ImagePlus className="h-6 w-6" aria-hidden="true" />
          ) : (
            <UploadCloud className="h-6 w-6" aria-hidden="true" />
          )}
        </span>
        <p className="mt-4 text-sm font-bold text-slate-900">
          Drop a fundus image here
        </p>
        <p className="mt-1 text-xs leading-5 text-slate-500">
          or click to browse · JPEG, PNG, TIFF · maximum 25 MB
        </p>
      </div>

      {validationError && (
        <p className="flex items-start gap-2 text-xs font-medium text-red-700" role="alert">
          <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" aria-hidden="true" />
          {validationError}
        </p>
      )}
    </section>
  );
}

export { formatBytes, loadImageMetadata, validateFile };
