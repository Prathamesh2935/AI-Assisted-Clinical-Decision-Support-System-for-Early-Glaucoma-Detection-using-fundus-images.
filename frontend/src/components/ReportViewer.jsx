import { useEffect, useState } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  ClipboardCheck,
  Download,
  FileText,
  LoaderCircle,
  RefreshCw,
  ShieldCheck,
} from "lucide-react";

const EMPTY_SIGNOFF = {
  clinician_name: "",
  credentials: "",
  decision: "further_review",
};

function riskClasses(riskLevel) {
  if (riskLevel === "High") return "border-red-200 bg-red-50 text-red-700";
  if (riskLevel === "Low") return "border-emerald-200 bg-emerald-50 text-emerald-700";
  if (riskLevel === "Moderate") return "border-amber-200 bg-amber-50 text-amber-700";
  return "border-violet-200 bg-violet-50 text-violet-700";
}

export default function ReportViewer({
  analysis,
  pdfBlob,
  isGenerating = false,
  error,
  onGenerate,
  onDownload,
}) {
  const [signoff, setSignoff] = useState(EMPTY_SIGNOFF);
  const [localValidation, setLocalValidation] = useState(null);
  const [previewUrl, setPreviewUrl] = useState(null);

  useEffect(() => {
    setSignoff(EMPTY_SIGNOFF);
    setLocalValidation(null);
  }, [analysis?.analysis_id]);

  useEffect(() => {
    if (!pdfBlob) {
      setPreviewUrl(null);
      return undefined;
    }
    const objectUrl = URL.createObjectURL(pdfBlob);
    setPreviewUrl(objectUrl);
    return () => URL.revokeObjectURL(objectUrl);
  }, [pdfBlob]);

  if (!analysis || analysis.status !== "completed") return null;

  const diagnosis = analysis.diagnosis ?? {};
  const segmentation = diagnosis.segmentation ?? {};
  const recommendations = analysis.recommendations ?? [];

  const updateSignoff = (event) => {
    const { name, value } = event.target;
    setSignoff((current) => ({ ...current, [name]: value }));
  };

  const handleGenerate = async () => {
    if (!signoff.clinician_name.trim()) {
      setLocalValidation("Enter the reviewing clinician's name before generating a report.");
      return;
    }
    setLocalValidation(null);
    await onGenerate({
      clinician_name: signoff.clinician_name.trim(),
      credentials: signoff.credentials.trim() || null,
      decision: signoff.decision,
      signed_at: new Date().toISOString(),
    });
  };

  return (
    <section className="clinical-panel overflow-hidden" aria-labelledby="report-heading">
      <div className="flex flex-col gap-4 border-b border-slate-200 px-5 py-5 sm:flex-row sm:items-center sm:justify-between sm:px-6">
        <div className="flex items-start gap-3">
          <span className="flex h-10 w-10 shrink-0 items-center justify-center rounded-xl bg-blue-50 text-blue-700">
            <FileText className="h-5 w-5" aria-hidden="true" />
          </span>
          <div>
            <p className="text-xs font-semibold uppercase tracking-[0.16em] text-blue-700">
              Clinical Documentation
            </p>
            <h2 id="report-heading" className="mt-1 text-xl font-bold text-slate-950">
              Report & Sign-off
            </h2>
            <p className="mt-1 text-xs text-slate-500">
              Review, attest, preview, and download the clinical PDF.
            </p>
          </div>
        </div>
        <span
          className={`inline-flex w-fit items-center gap-2 rounded-full border px-3 py-1.5 text-xs font-bold ${riskClasses(
            diagnosis.risk_level,
          )}`}
        >
          {diagnosis.risk_level ?? "Indeterminate"} risk
        </span>
      </div>

      <div className="grid gap-6 p-5 sm:p-6 xl:grid-cols-[0.88fr_1.12fr]">
        <div className="space-y-5">
          <div className="rounded-2xl border border-slate-200 bg-slate-50 p-4">
            <div className="flex items-center gap-2">
              <ClipboardCheck className="h-4 w-4 text-blue-700" aria-hidden="true" />
              <h3 className="text-sm font-bold text-slate-900">Clinical Recommendations</h3>
            </div>
            <ol className="mt-3 space-y-2.5">
              {recommendations.map((recommendation, index) => (
                <li key={`${index}-${recommendation.slice(0, 20)}`} className="flex gap-3 text-sm leading-6 text-slate-700">
                  <span className="flex h-5 w-5 shrink-0 items-center justify-center rounded-full bg-blue-100 text-[11px] font-bold text-blue-700">
                    {index + 1}
                  </span>
                  <span>{recommendation}</span>
                </li>
              ))}
            </ol>
          </div>

          <div className="grid grid-cols-3 gap-3">
            <div className="rounded-xl border border-slate-200 p-3 text-center">
              <p className="text-[10px] font-bold uppercase tracking-wide text-slate-500">CDR</p>
              <p className="mt-1 text-lg font-bold tabular-nums text-slate-950">
                {diagnosis.cdr == null ? "N/A" : Number(diagnosis.cdr).toFixed(3)}
              </p>
            </div>
            <div className="rounded-xl border border-slate-200 p-3 text-center">
              <p className="text-[10px] font-bold uppercase tracking-wide text-slate-500">Reliability</p>
              <p className="mt-1 text-lg font-bold tabular-nums text-slate-950">
                {Number(diagnosis.reliability_score ?? 0).toFixed(0)}%
              </p>
            </div>
            <div className="rounded-xl border border-slate-200 p-3 text-center">
              <p className="text-[10px] font-bold uppercase tracking-wide text-slate-500">Disc px</p>
              <p className="mt-1 text-lg font-bold tabular-nums text-slate-950">
                {Number(segmentation.disc_pixels ?? 0).toLocaleString()}
              </p>
            </div>
          </div>

          <div className="rounded-2xl border border-slate-200 p-4">
            <div className="flex items-center gap-2">
              <ShieldCheck className="h-4 w-4 text-emerald-700" aria-hidden="true" />
              <h3 className="text-sm font-bold text-slate-900">Clinician Attestation</h3>
            </div>
            <p className="mt-1 text-xs leading-5 text-slate-500">
              Sign-off records review metadata; it is not a cryptographic digital signature.
            </p>

            <div className="mt-4 grid gap-3 sm:grid-cols-2">
              <label className="sm:col-span-2">
                <span className="clinical-label">Reviewing clinician</span>
                <input
                  className="clinical-input"
                  name="clinician_name"
                  value={signoff.clinician_name}
                  onChange={updateSignoff}
                  maxLength={120}
                  autoComplete="name"
                  placeholder="Full name"
                />
              </label>
              <label>
                <span className="clinical-label">Credentials</span>
                <input
                  className="clinical-input"
                  name="credentials"
                  value={signoff.credentials}
                  onChange={updateSignoff}
                  maxLength={80}
                  placeholder="MD, OD, etc."
                />
              </label>
              <label>
                <span className="clinical-label">Review decision</span>
                <select
                  className="clinical-input"
                  name="decision"
                  value={signoff.decision}
                  onChange={updateSignoff}
                >
                  <option value="agree">Agree</option>
                  <option value="disagree">Disagree</option>
                  <option value="further_review">Further review</option>
                </select>
              </label>
            </div>

            {localValidation && (
              <p className="mt-3 flex items-center gap-2 text-xs font-semibold text-red-700" role="alert">
                <AlertTriangle className="h-4 w-4" aria-hidden="true" />
                {localValidation}
              </p>
            )}
            {error && (
              <p className="mt-3 flex items-center gap-2 text-xs font-semibold text-red-700" role="alert">
                <AlertTriangle className="h-4 w-4" aria-hidden="true" />
                {error}
              </p>
            )}

            <div className="mt-4 flex flex-col gap-2 sm:flex-row">
              <button
                type="button"
                className="clinical-button-primary flex-1"
                onClick={handleGenerate}
                disabled={isGenerating}
              >
                {isGenerating ? (
                  <LoaderCircle className="h-4 w-4 animate-spin" aria-hidden="true" />
                ) : pdfBlob ? (
                  <RefreshCw className="h-4 w-4" aria-hidden="true" />
                ) : (
                  <Download className="h-4 w-4" aria-hidden="true" />
                )}
                {isGenerating
                  ? "Generating report…"
                  : pdfBlob
                    ? "Regenerate & Download Report"
                    : "Generate & Download Clinical PDF Report"}
              </button>
              {pdfBlob && (
                <button
                  type="button"
                  className="clinical-button-secondary"
                  onClick={onDownload}
                  disabled={isGenerating}
                >
                  <Download className="h-4 w-4" aria-hidden="true" />
                  Download
                </button>
              )}
            </div>
          </div>
        </div>

        <div className="min-h-[620px] overflow-hidden rounded-2xl border border-slate-200 bg-slate-100">
          {previewUrl ? (
            <iframe
              key={previewUrl}
              src={previewUrl}
              title="Clinical PDF report preview"
              className="h-[620px] w-full border-0 bg-white"
            />
          ) : (
            <div className="flex h-[620px] flex-col items-center justify-center px-8 text-center">
              <span className="flex h-14 w-14 items-center justify-center rounded-2xl bg-white text-slate-400 shadow-sm">
                <FileText className="h-7 w-7" aria-hidden="true" />
              </span>
              <h3 className="mt-4 font-bold text-slate-800">PDF preview not generated</h3>
              <p className="mt-2 max-w-sm text-sm leading-6 text-slate-500">
                Complete clinician sign-off and generate the report to preview it here.
              </p>
              <div className="mt-5 flex items-center gap-2 text-xs font-semibold text-emerald-700">
                <CheckCircle2 className="h-4 w-4" aria-hidden="true" />
                Diagnostic payload is ready
              </div>
            </div>
          )}
        </div>
      </div>
    </section>
  );
}
