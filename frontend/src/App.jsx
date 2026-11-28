import { useEffect, useRef, useState } from "react";
import {
  Activity,
  AlertTriangle,
  BrainCircuit,
  CheckCircle2,
  ClipboardCheck,
  FileSearch,
  HeartPulse,
  LoaderCircle,
  LockKeyhole,
  RefreshCw,
  ScanEye,
  Server,
  ShieldCheck,
  Sparkles,
  Stethoscope,
} from "lucide-react";
import {
  analyzeFundusImage,
  checkBackendHealth,
  downloadBlob,
  generateClinicalReport,
  reportFilename,
} from "./api/client";
import DiagnosticDashboard from "./components/DiagnosticDashboard";
import ImageUploader, { loadImageMetadata } from "./components/ImageUploader";
import PatientMetadataForm from "./components/PatientMetadataForm";
import ReportViewer from "./components/ReportViewer";

const EMPTY_PATIENT = {
  patient_id: "",
  patient_name: "",
  date_of_birth: "",
  eye: "UNKNOWN",
  referring_clinician: "",
  institution: "",
};

function HealthBadge({ health }) {
  const config = {
    checking: {
      label: "Checking backend",
      classes: "border-slate-200 bg-slate-50 text-slate-600",
      icon: LoaderCircle,
    },
    online: {
      label: "Models ready",
      classes: "border-emerald-200 bg-emerald-50 text-emerald-700",
      icon: CheckCircle2,
    },
    degraded: {
      label: "Models loading",
      classes: "border-amber-200 bg-amber-50 text-amber-700",
      icon: LoaderCircle,
    },
    offline: {
      label: "Backend offline",
      classes: "border-red-200 bg-red-50 text-red-700",
      icon: AlertTriangle,
    },
  }[health.state];
  const Icon = config.icon;

  return (
    <span
      className={`inline-flex items-center gap-2 rounded-full border px-3 py-1.5 text-xs font-bold ${config.classes}`}
      role="status"
    >
      <Icon
        className={`h-3.5 w-3.5 ${health.state === "checking" || health.state === "degraded" ? "animate-spin" : ""}`}
        aria-hidden="true"
      />
      {config.label}
      {health.device ? ` · ${health.device.toUpperCase()}` : ""}
    </span>
  );
}

function WorkflowSteps({ hasImage, isAnalyzing, hasResults, hasReport }) {
  const steps = [
    {
      title: "Upload & validate",
      description: "IQA and metadata",
      complete: Boolean(hasImage),
      active: !hasImage,
      icon: FileSearch,
    },
    {
      title: "Multi-evidence analysis",
      description: "Segmentation + classifier",
      complete: hasResults,
      active: hasImage && !hasResults,
      icon: BrainCircuit,
    },
    {
      title: "Clinical report",
      description: "Review, sign, download",
      complete: hasReport,
      active: hasResults && !hasReport,
      icon: ClipboardCheck,
    },
  ];

  return (
    <div className="grid gap-3 sm:grid-cols-3">
      {steps.map((step, index) => {
        const Icon = step.icon;
        return (
          <div
            key={step.title}
            className={`flex items-center gap-3 rounded-2xl border px-4 py-3 ${
              step.active
                ? "border-blue-200 bg-blue-50"
                : step.complete
                  ? "border-emerald-200 bg-emerald-50/70"
                  : "border-slate-200 bg-white"
            }`}
          >
            <span
              className={`flex h-9 w-9 shrink-0 items-center justify-center rounded-xl ${
                step.active
                  ? "bg-blue-100 text-blue-700"
                  : step.complete
                    ? "bg-emerald-100 text-emerald-700"
                    : "bg-slate-100 text-slate-500"
              }`}
            >
              {step.complete ? (
                <CheckCircle2 className="h-4 w-4" aria-hidden="true" />
              ) : (
                <Icon className={`h-4 w-4 ${isAnalyzing && step.active ? "animate-pulse" : ""}`} aria-hidden="true" />
              )}
            </span>
            <div className="min-w-0">
              <p className="truncate text-xs font-bold text-slate-900">
                <span className="mr-1 text-slate-400">{index + 1}.</span>
                {step.title}
              </p>
              <p className="truncate text-[11px] text-slate-500">{step.description}</p>
            </div>
          </div>
        );
      })}
    </div>
  );
}

function EmptyResults() {
  return (
    <section className="clinical-panel flex min-h-[620px] flex-col items-center justify-center overflow-hidden p-8 text-center">
      <div className="relative">
        <span className="flex h-20 w-20 items-center justify-center rounded-3xl bg-gradient-to-br from-blue-100 to-teal-100 text-blue-700 shadow-sm">
          <ScanEye className="h-10 w-10" aria-hidden="true" />
        </span>
        <Sparkles className="absolute -right-2 -top-2 h-6 w-6 text-teal-600" aria-hidden="true" />
      </div>
      <p className="mt-6 text-xs font-bold uppercase tracking-[0.2em] text-blue-700">
        Awaiting fundus image
      </p>
      <h2 className="mt-2 max-w-lg text-2xl font-bold text-slate-950">
        Multi-evidence clinical analysis will appear here
      </h2>
      <p className="mt-3 max-w-xl text-sm leading-6 text-slate-500">
        Upload a fundus photograph to assess image quality, segment the optic disc
        and cup, estimate CDR, classify glaucoma probability, and generate a
        pixel-level LayerCAM explanation.
      </p>
      <div className="mt-7 grid w-full max-w-2xl gap-3 text-left sm:grid-cols-3">
        {[
          ["IQA", "Blur, exposure, contrast"],
          ["Anatomy", "Disc, cup & CDR"],
          ["XAI", "Classifier LayerCAM"],
        ].map(([title, detail]) => (
          <div key={title} className="rounded-2xl border border-slate-200 bg-slate-50 p-4">
            <p className="text-sm font-bold text-slate-800">{title}</p>
            <p className="mt-1 text-xs text-slate-500">{detail}</p>
          </div>
        ))}
      </div>
    </section>
  );
}

function RejectedResults({ iqa, onReset }) {
  const metrics = iqa.metrics ?? {};
  const invalidImageType = iqa.rejection_reasons.some((reason) =>
    reason.startsWith("INVALID IMAGE TYPE"),
  );
  return (
    <section className="clinical-panel overflow-hidden">
      <div className="border-b border-red-100 bg-red-50 px-6 py-5">
        <div className="flex items-start gap-3">
          <span className="flex h-11 w-11 shrink-0 items-center justify-center rounded-2xl bg-red-100 text-red-700">
            <AlertTriangle className="h-5 w-5" aria-hidden="true" />
          </span>
          <div>
            <p className="text-xs font-bold uppercase tracking-widest text-red-700">IQA rejection</p>
            <h2 className="mt-1 text-2xl font-bold text-red-950">
              {invalidImageType ? "Unsupported image type" : "Image is not suitable for AI analysis"}
            </h2>
            <p className="mt-2 text-sm leading-6 text-red-800">
              {invalidImageType
                ? "Please upload a proper retinal fundus photograph. Segmentation and classification were not run."
                : "Retake the image under proper illumination and focus. Clinical inference was not performed to avoid an unreliable result."}
            </p>
          </div>
        </div>
      </div>
      <div className="grid gap-6 p-6 lg:grid-cols-[1fr_0.8fr]">
        <div>
          <h3 className="text-sm font-bold text-slate-900">Explicit rejection reasons</h3>
          <ul className="mt-3 space-y-3">
            {iqa.rejection_reasons.map((reason) => (
              <li key={reason} className="flex gap-3 rounded-xl border border-red-100 bg-red-50/60 p-4 text-sm text-red-900">
                <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" aria-hidden="true" />
                {reason}
              </li>
            ))}
          </ul>
          <button type="button" className="clinical-button-primary mt-5" onClick={onReset}>
            <RefreshCw className="h-4 w-4" aria-hidden="true" />
            Upload another image
          </button>
        </div>
        <div className="rounded-2xl border border-slate-200 bg-slate-50 p-5">
          <h3 className="text-sm font-bold text-slate-900">Measured quality</h3>
          <dl className="mt-4 space-y-3 text-sm">
            {[
              ["Laplacian variance", metrics.laplacian_variance ?? "—", "≥ 30"],
              ["Brightness mean", metrics.mean_brightness ?? "—", "25–215"],
              ["RMS contrast", metrics.rms_contrast ?? "—", "≥ 12"],
              ["Resolution", metrics.resolution ?? "—", "≥ 300 × 300"],
            ].map(([label, value, threshold]) => (
              <div key={label} className="flex items-center justify-between gap-4 border-b border-slate-200 pb-3 last:border-0">
                <dt className="text-slate-600">{label}</dt>
                <dd className="text-right">
                  <span className="font-bold tabular-nums text-slate-950">{value}</span>
                  <span className="ml-2 text-[11px] text-slate-400">{threshold}</span>
                </dd>
              </div>
            ))}
          </dl>
        </div>
      </div>
    </section>
  );
}

export default function App() {
  const [patient, setPatient] = useState(EMPTY_PATIENT);
  const [selectedFile, setSelectedFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState(null);
  const [imageMetadata, setImageMetadata] = useState(null);
  const [analysis, setAnalysis] = useState(null);
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [analysisError, setAnalysisError] = useState(null);
  const [pdfBlob, setPdfBlob] = useState(null);
  const [isGeneratingPdf, setIsGeneratingPdf] = useState(false);
  const [pdfError, setPdfError] = useState(null);
  const [health, setHealth] = useState({ state: "checking", device: null });
  const analysisAbortRef = useRef(null);
  const reportAbortRef = useRef(null);
  const resultsRef = useRef(null);

  useEffect(() => {
    const controller = new AbortController();
    let active = true;

    const checkHealth = async () => {
      try {
        const payload = await checkBackendHealth({ signal: controller.signal });
        if (!active) return;
        setHealth({
          state: payload.models_loaded ? "online" : "degraded",
          device: payload.device,
        });
      } catch (error) {
        if (!active || error.name === "AbortError") return;
        setHealth({ state: "offline", device: null });
      }
    };

    checkHealth();
    const interval = window.setInterval(checkHealth, 30000);
    return () => {
      active = false;
      controller.abort();
      window.clearInterval(interval);
    };
  }, []);

  useEffect(
    () => () => {
      analysisAbortRef.current?.abort();
      reportAbortRef.current?.abort();
    },
    [],
  );

  useEffect(() => {
    if (!selectedFile) {
      setPreviewUrl(null);
      setImageMetadata(null);
      return undefined;
    }

    const objectUrl = URL.createObjectURL(selectedFile);
    setPreviewUrl(objectUrl);
    let active = true;
    loadImageMetadata(objectUrl).then((metadata) => {
      if (active) setImageMetadata(metadata);
    });
    return () => {
      active = false;
      URL.revokeObjectURL(objectUrl);
    };
  }, [selectedFile]);

  const clearAnalysisState = () => {
    analysisAbortRef.current?.abort();
    reportAbortRef.current?.abort();
    setAnalysis(null);
    setAnalysisError(null);
    setPdfBlob(null);
    setPdfError(null);
  };

  const handleFileSelect = (file) => {
    clearAnalysisState();
    setSelectedFile(file);
  };

  const handleClearFile = () => {
    clearAnalysisState();
    setSelectedFile(null);
  };

  const handleAnalyze = async () => {
    if (!selectedFile || isAnalyzing) return;
    analysisAbortRef.current?.abort();
    const controller = new AbortController();
    analysisAbortRef.current = controller;
    setIsAnalyzing(true);
    setAnalysisError(null);
    setPdfBlob(null);
    setPdfError(null);

    try {
      const result = await analyzeFundusImage(selectedFile, patient, {
        signal: controller.signal,
      });
      setAnalysis(result);
      window.requestAnimationFrame(() =>
        resultsRef.current?.scrollIntoView({ behavior: "smooth", block: "start" }),
      );
    } catch (error) {
      if (error.name !== "AbortError") {
        setAnalysisError(
          error.requestId
            ? `${error.message} (Request ID: ${error.requestId})`
            : error.message,
        );
      }
    } finally {
      if (analysisAbortRef.current === controller) {
        analysisAbortRef.current = null;
        setIsAnalyzing(false);
      }
    }
  };

  const handleGenerateReport = async (signoff) => {
    if (!analysis || isGeneratingPdf) return;
    reportAbortRef.current?.abort();
    const controller = new AbortController();
    reportAbortRef.current = controller;
    setIsGeneratingPdf(true);
    setPdfError(null);

    try {
      const reportPayload = { ...analysis, signoff };
      const blob = await generateClinicalReport(reportPayload, {
        signal: controller.signal,
      });
      setPdfBlob(blob);
      downloadBlob(blob, reportFilename(analysis.analysis_id));
    } catch (error) {
      if (error.name !== "AbortError") {
        setPdfError(
          error.requestId
            ? `${error.message} (Request ID: ${error.requestId})`
            : error.message,
        );
      }
    } finally {
      if (reportAbortRef.current === controller) {
        reportAbortRef.current = null;
        setIsGeneratingPdf(false);
      }
    }
  };

  const handleDownloadReport = () => {
    if (pdfBlob && analysis) {
      downloadBlob(pdfBlob, reportFilename(analysis.analysis_id));
    }
  };

  return (
    <div className="min-h-screen">
      <header className="border-b border-slate-200/80 bg-white/90 backdrop-blur-xl">
        <div className="mx-auto flex max-w-[1600px] flex-col gap-4 px-4 py-4 sm:px-6 lg:flex-row lg:items-center lg:justify-between lg:px-8">
          <div className="flex items-start gap-3">
            <span className="flex h-11 w-11 shrink-0 items-center justify-center rounded-2xl bg-gradient-to-br from-blue-700 to-teal-700 text-white shadow-lg shadow-blue-900/15">
              <HeartPulse className="h-6 w-6" aria-hidden="true" />
            </span>
            <div>
              <p className="text-[10px] font-bold uppercase tracking-[0.2em] text-blue-700">
                Multi-Evidence AI Clinical Support
              </p>
              <h1 className="mt-0.5 text-lg font-black tracking-tight text-slate-950 sm:text-xl">
                Glaucoma-CAD: Clinical Decision Dashboard
              </h1>
              <p className="mt-1 text-xs text-slate-500">
                IQA · Segmentation · EfficientNet · Trust Fusion · LayerCAM
              </p>
            </div>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <HealthBadge health={health} />
            <span className="inline-flex items-center gap-1.5 rounded-full border border-blue-200 bg-blue-50 px-3 py-1.5 text-xs font-bold text-blue-700">
              <ShieldCheck className="h-3.5 w-3.5" aria-hidden="true" />
              CLINICIAN REVIEW REQUIRED
            </span>
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-[1600px] space-y-6 px-4 py-6 sm:px-6 lg:px-8 lg:py-8">
        <WorkflowSteps
          hasImage={Boolean(selectedFile)}
          isAnalyzing={isAnalyzing}
          hasResults={Boolean(analysis)}
          hasReport={Boolean(pdfBlob)}
        />

        {analysisError && (
          <div className="flex items-start gap-3 rounded-2xl border border-red-200 bg-red-50 p-4 text-sm text-red-900" role="alert">
            <AlertTriangle className="mt-0.5 h-5 w-5 shrink-0" aria-hidden="true" />
            <div>
              <p className="font-bold">Analysis request failed</p>
              <p className="mt-1 leading-6">{analysisError}</p>
            </div>
          </div>
        )}

        <div className="grid items-start gap-6 xl:grid-cols-[380px_minmax(0,1fr)]">
          <aside className="clinical-panel space-y-6 p-5 xl:sticky xl:top-6">
            <PatientMetadataForm
              metadata={patient}
              onChange={setPatient}
              disabled={isAnalyzing}
            />
            <div className="border-t border-slate-200 pt-5">
              <div className="mb-4 flex items-start gap-3">
                <span className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl bg-teal-50 text-teal-700">
                  <Activity className="h-4 w-4" aria-hidden="true" />
                </span>
                <div>
                  <h2 className="font-bold text-slate-900">Fundus Image</h2>
                  <p className="text-xs text-slate-500">IQA is applied before inference</p>
                </div>
              </div>
              <ImageUploader
                file={selectedFile}
                previewUrl={previewUrl}
                imageMetadata={imageMetadata}
                iqa={analysis?.iqa}
                disabled={isAnalyzing}
                onFileSelect={handleFileSelect}
                onClear={handleClearFile}
              />
            </div>

            <button
              type="button"
              className="clinical-button-primary w-full"
              onClick={handleAnalyze}
              disabled={!selectedFile || isAnalyzing}
            >
              {isAnalyzing ? (
                <LoaderCircle className="h-4 w-4 animate-spin" aria-hidden="true" />
              ) : (
                <BrainCircuit className="h-4 w-4" aria-hidden="true" />
              )}
              {isAnalyzing ? "Running clinical inference…" : "Run Multi-Evidence Analysis"}
            </button>

            <div className="flex items-start gap-2 rounded-xl border border-slate-200 bg-slate-50 p-3 text-[11px] leading-5 text-slate-600">
              <LockKeyhole className="mt-0.5 h-3.5 w-3.5 shrink-0" aria-hidden="true" />
              AI output is decision support only and must not be used as an autonomous diagnosis.
            </div>
          </aside>

          <div ref={resultsRef} className="min-w-0 space-y-6 scroll-mt-6">
            {!analysis && !isAnalyzing && <EmptyResults />}
            {isAnalyzing && (
              <>
                <div className="flex items-center gap-3 rounded-2xl border border-blue-200 bg-blue-50 p-4 text-sm font-semibold text-blue-900">
                  <LoaderCircle className="h-5 w-5 animate-spin" aria-hidden="true" />
                  Running IQA, segmentation, EfficientNet classification, and LayerCAM…
                </div>
                <DiagnosticDashboard isLoading />
              </>
            )}
            {analysis?.status === "rejected" && (
              <RejectedResults iqa={analysis.iqa} onReset={handleClearFile} />
            )}
            {analysis?.status === "completed" && (
              <DiagnosticDashboard result={analysis} />
            )}
            {analysis?.status === "completed" && (
              <ReportViewer
                analysis={analysis}
                pdfBlob={pdfBlob}
                isGenerating={isGeneratingPdf}
                error={pdfError}
                onGenerate={handleGenerateReport}
                onDownload={handleDownloadReport}
              />
            )}
          </div>
        </div>
      </main>

      <footer className="border-t border-slate-200 bg-white/70">
        <div className="mx-auto flex max-w-[1600px] flex-col gap-2 px-4 py-5 text-xs text-slate-500 sm:flex-row sm:items-center sm:justify-between sm:px-6 lg:px-8">
          <p className="flex items-center gap-2">
            <Server className="h-3.5 w-3.5" aria-hidden="true" />
            Glaucoma-CAD · Clinical decision support interface
          </p>
          <p className="flex items-center gap-2">
            <Stethoscope className="h-3.5 w-3.5" aria-hidden="true" />
            For qualified eye-care professionals only
          </p>
        </div>
      </footer>
    </div>
  );
}
