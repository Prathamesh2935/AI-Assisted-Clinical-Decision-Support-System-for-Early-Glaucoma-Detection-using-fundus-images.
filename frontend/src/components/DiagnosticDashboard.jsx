import { useMemo, useState } from "react";

const TABS = [
  { id: "anatomy", label: "Anatomical Evidence" },
  { id: "classifier", label: "Deep Learning Classifier" },
  { id: "xai", label: "Explainable AI (XAI)" },
  { id: "fusion", label: "Trust & Decision Support" },
];

function clamp(value, minimum, maximum) {
  return Math.min(Math.max(Number(value) || 0, minimum), maximum);
}

function formatPercent(value) {
  const probability = clamp(value, 0, 1);
  return `${(probability * 100).toFixed(1)}%`;
}

function riskClasses(riskLevel) {
  switch (riskLevel) {
    case "High":
      return "border-red-200 bg-red-50 text-red-700";
    case "Low":
      return "border-emerald-200 bg-emerald-50 text-emerald-700";
    case "Moderate":
      return "border-amber-200 bg-amber-50 text-amber-700";
    default:
      return "border-violet-200 bg-violet-50 text-violet-700";
  }
}

function EvidenceImage({ src, alt, label }) {
  return (
    <figure className="overflow-hidden rounded-2xl border border-slate-200 bg-slate-950 shadow-sm">
      <div className="aspect-square w-full">
        {src ? (
          <img
            src={src}
            alt={alt}
            className="h-full w-full object-contain"
          />
        ) : (
          <div className="flex h-full items-center justify-center px-6 text-center text-sm text-slate-300">
            Visual evidence is unavailable.
          </div>
        )}
      </div>
      <figcaption className="border-t border-slate-200 bg-white px-4 py-3 text-xs font-semibold uppercase tracking-wider text-slate-600">
        {label}
      </figcaption>
    </figure>
  );
}

function ProbabilityBar({ label, value, colorClass }) {
  const percentage = clamp(value, 0, 1) * 100;

  return (
    <div>
      <div className="mb-2 flex items-center justify-between text-sm">
        <span className="font-medium text-slate-700">{label}</span>
        <span className="font-semibold tabular-nums text-slate-900">
          {percentage.toFixed(1)}%
        </span>
      </div>
      <div
        className="h-3 overflow-hidden rounded-full bg-slate-100"
        role="progressbar"
        aria-label={label}
        aria-valuemin="0"
        aria-valuemax="100"
        aria-valuenow={percentage}
      >
        <div
          className={`h-full rounded-full transition-[width] duration-500 ${colorClass}`}
          style={{ width: `${percentage}%` }}
        />
      </div>
    </div>
  );
}

function CdrGauge({ cdr, verticalCdr, areaCdr }) {
  const value = cdr == null ? 0 : clamp(cdr, 0, 1);
  const percentage = value * 100;
  const angle = Math.min(180, value * 180);
  const needleRotation = angle - 90;

  return (
    <div className="flex flex-col items-center">
      <div
        className="relative h-40 w-64 overflow-hidden rounded-t-full border-[14px] border-b-0 border-slate-100"
        role="img"
        aria-label={`Cup-to-disc ratio ${value.toFixed(3)}`}
      >
        <div className="absolute inset-x-0 bottom-0 h-2 bg-gradient-to-r from-emerald-400 via-amber-400 to-red-500" />
        <div
          className="absolute bottom-0 left-1/2 h-28 w-1 origin-bottom -translate-x-1/2 bg-slate-800 transition-transform duration-500"
          style={{ transform: `translateX(-50%) rotate(${needleRotation}deg)` }}
        />
        <div className="absolute bottom-[-14px] left-1/2 h-7 w-7 -translate-x-1/2 rounded-full border-4 border-white bg-slate-800 shadow" />
      </div>
      <div className="w-64 rounded-b-2xl border border-t-0 border-slate-200 bg-white px-5 py-4 text-center shadow-sm">
        <p className="text-3xl font-bold tabular-nums text-slate-950">
          {cdr == null ? "N/A" : value.toFixed(3)}
        </p>
        <p className="mt-1 text-xs uppercase tracking-widest text-slate-500">
          Cup-to-disc ratio · {percentage.toFixed(1)}%
        </p>
        <div className="mt-2 flex justify-center gap-3 text-[11px] text-slate-500">
          <span>Vertical: {verticalCdr == null ? "N/A" : Number(verticalCdr).toFixed(3)}</span>
          <span>Area: {areaCdr == null ? "N/A" : Number(areaCdr).toFixed(3)}</span>
        </div>
      </div>
    </div>
  );
}

function LoadingDashboard() {
  return (
    <div className="animate-pulse rounded-3xl border border-slate-200 bg-white p-6 shadow-sm">
      <div className="h-5 w-64 rounded bg-slate-200" />
      <div className="mt-6 grid gap-5 lg:grid-cols-2">
        <div className="aspect-square rounded-2xl bg-slate-100" />
        <div className="space-y-4">
          <div className="h-12 rounded-xl bg-slate-100" />
          <div className="h-12 rounded-xl bg-slate-100" />
          <div className="h-40 rounded-xl bg-slate-100" />
        </div>
      </div>
    </div>
  );
}

export default function DiagnosticDashboard({ result, isLoading = false }) {
  const [activeTab, setActiveTab] = useState("anatomy");
  const [overlayOpacity, setOverlayOpacity] = useState(72);
  const [xaiMode, setXaiMode] = useState("layercam");

  const diagnosis = result?.diagnosis ?? {};
  const segmentation = diagnosis.segmentation ?? {};
  const classification = diagnosis.classification ?? {};
  const fusion = diagnosis.fusion ?? {};
  const artifacts = result?.artifacts ?? {};
  const recommendations = result?.recommendations ?? [];

  const layercamImage = useMemo(
    () => artifacts.layercam_heatmap_base64 ?? artifacts.activation_map ?? null,
    [artifacts],
  );

  if (isLoading) {
    return <LoadingDashboard />;
  }

  if (!result || result.status === "rejected") {
    return (
      <section className="rounded-3xl border border-slate-200 bg-white p-8 text-center shadow-sm">
        <h2 className="text-lg font-semibold text-slate-900">
          Diagnostic results are not available
        </h2>
        <p className="mt-2 text-sm text-slate-500">
          Upload an image that passes image quality assessment to view diagnostic evidence.
        </p>
      </section>
    );
  }

  const normalProbability = classification.normal_probability ?? 0;
  const glaucomaProbability = classification.glaucoma_probability ?? 0;
  const reliability = clamp(diagnosis.reliability_score, 0, 100);
  const cdr = diagnosis.cdr ?? null;

  return (
    <section className="overflow-hidden rounded-3xl border border-slate-200 bg-slate-50 shadow-sm">
      <div className="border-b border-slate-200 bg-white px-5 pt-5">
        <div className="flex flex-col gap-1 sm:flex-row sm:items-end sm:justify-between">
          <div>
            <p className="text-xs font-semibold uppercase tracking-[0.18em] text-blue-600">
              Multi-Evidence Analysis
            </p>
            <h2 className="mt-1 text-2xl font-bold text-slate-950">
              Diagnostic Evidence Dashboard
            </h2>
          </div>
          <div
            className={`mb-1 inline-flex w-fit items-center rounded-full border px-4 py-1.5 text-sm font-bold ${riskClasses(
              diagnosis.risk_level,
            )}`}
          >
            {diagnosis.risk_level ?? "Indeterminate"} glaucoma risk
          </div>
        </div>

        <div className="mt-5 flex gap-1 overflow-x-auto" role="tablist">
          {TABS.map((tab) => (
            <button
              key={tab.id}
              type="button"
              role="tab"
              aria-selected={activeTab === tab.id}
              onClick={() => setActiveTab(tab.id)}
              className={`whitespace-nowrap border-b-2 px-4 py-3 text-sm font-semibold transition-colors ${
                activeTab === tab.id
                  ? "border-blue-600 text-blue-700"
                  : "border-transparent text-slate-500 hover:text-slate-800"
              }`}
            >
              {tab.label}
            </button>
          ))}
        </div>
      </div>

      <div className="p-5 sm:p-6">
        {activeTab === "anatomy" && (
          <div className="grid gap-6 xl:grid-cols-[1.3fr_0.7fr]">
            <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
              <div className="mb-4 flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
                <div>
                  <h3 className="font-semibold text-slate-900">
                    Segmentation Overlay
                  </h3>
                  <p className="text-xs text-slate-500">
                    Green: optic disc · Red: optic cup
                  </p>
                </div>
                <label className="min-w-52 text-xs font-semibold text-slate-600">
                  Overlay opacity: {overlayOpacity}%
                  <input
                    type="range"
                    min="0"
                    max="100"
                    value={overlayOpacity}
                    onChange={(event) => setOverlayOpacity(event.target.value)}
                    className="mt-2 w-full accent-blue-600"
                  />
                </label>
              </div>
              <div className="relative aspect-square overflow-hidden rounded-2xl bg-slate-950">
                {artifacts.original_image && (
                  <img
                    src={artifacts.original_image}
                    alt="Original fundus image"
                    className="h-full w-full object-contain"
                  />
                )}
                {artifacts.segmentation_overlay && (
                  <img
                    src={artifacts.segmentation_overlay}
                    alt="Disc and cup segmentation overlay"
                    className="absolute inset-0 h-full w-full object-contain transition-opacity"
                    style={{ opacity: overlayOpacity / 100 }}
                  />
                )}
              </div>
            </div>

            <div className="space-y-6">
              <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
                <h3 className="mb-4 font-semibold text-slate-900">
                  Anatomical Evidence
                </h3>
                <CdrGauge
                  cdr={cdr}
                  verticalCdr={segmentation.vertical_cdr}
                  areaCdr={segmentation.area_cdr}
                />
                <dl className="mt-5 grid grid-cols-2 gap-3 text-center">
                  <div className="rounded-xl bg-emerald-50 p-3">
                    <dt className="text-xs uppercase tracking-wide text-emerald-700">
                      Disc pixels
                    </dt>
                    <dd className="mt-1 font-bold tabular-nums text-emerald-950">
                      {Number(segmentation.disc_pixels ?? 0).toLocaleString()}
                    </dd>
                  </div>
                  <div className="rounded-xl bg-red-50 p-3">
                    <dt className="text-xs uppercase tracking-wide text-red-700">
                      Cup pixels
                    </dt>
                    <dd className="mt-1 font-bold tabular-nums text-red-950">
                      {Number(segmentation.cup_pixels ?? 0).toLocaleString()}
                    </dd>
                  </div>
                </dl>
              </div>
            </div>
          </div>
        )}

        {activeTab === "classifier" && (
          <div className="grid gap-6 lg:grid-cols-2">
            <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
              <p className="text-xs font-semibold uppercase tracking-widest text-blue-600">
                EfficientNet-V2-S
              </p>
              <h3 className="mt-1 text-xl font-bold text-slate-950">
                {classification.label ?? "Classification unavailable"}
              </h3>
              <p className="mt-1 text-sm text-slate-500">
                Confidence: {formatPercent(classification.confidence)}
              </p>
              <div className="mt-7 space-y-6">
                <ProbabilityBar
                  label="Normal probability"
                  value={normalProbability}
                  colorClass="bg-emerald-500"
                />
                <ProbabilityBar
                  label="Glaucoma probability"
                  value={glaucomaProbability}
                  colorClass="bg-red-500"
                />
              </div>
              <div className="mt-7 rounded-xl border border-blue-100 bg-blue-50 p-4 text-sm text-blue-900">
                Classification is evaluated on a 384×384 segmented optic-disc ROI.
              </div>
            </div>

            <EvidenceImage
              src={layercamImage}
              alt="LayerCAM feature activation map"
              label="LayerCAM classifier explanation"
            />
          </div>
        )}

        {activeTab === "xai" && (
          <div className="space-y-5">
            <div className="rounded-2xl border border-blue-200 bg-blue-50 p-4 text-sm leading-6 text-blue-950">
              <strong>LayerCAM Visual Explanation:</strong> Red/warm regions indicate
              specific neuroretinal rim and cup features that contributed most heavily
              to the AI prediction. This explanation supports review and should not be
              interpreted as a standalone diagnosis.
            </div>

            <div className="flex flex-col gap-3 rounded-2xl border border-slate-200 bg-white p-4 shadow-sm sm:flex-row sm:items-center sm:justify-between">
              <div>
                <h3 className="font-semibold text-slate-900">
                  Optic-Disc Explainability Comparison
                </h3>
                <p className="text-xs text-slate-500">
                  Target layer: <code>backbone.conv_head</code>
                </p>
              </div>
              <div
                className="inline-flex rounded-xl bg-slate-100 p-1"
                role="group"
                aria-label="LayerCAM display mode"
              >
                <button
                  type="button"
                  onClick={() => setXaiMode("roi")}
                  className={`rounded-lg px-4 py-2 text-xs font-semibold ${
                    xaiMode === "roi"
                      ? "bg-white text-slate-900 shadow-sm"
                      : "text-slate-500"
                  }`}
                >
                  Raw ROI
                </button>
                <button
                  type="button"
                  onClick={() => setXaiMode("layercam")}
                  className={`rounded-lg px-4 py-2 text-xs font-semibold ${
                    xaiMode === "layercam"
                      ? "bg-white text-blue-700 shadow-sm"
                      : "text-slate-500"
                  }`}
                >
                  LayerCAM Overlay
                </button>
              </div>
            </div>

            <div className="grid gap-5 md:grid-cols-2">
              <EvidenceImage
                src={artifacts.disc_roi_image}
                alt="Extracted optic-disc region of interest"
                label="Extracted optic-disc ROI"
              />
              <EvidenceImage
                src={xaiMode === "layercam" ? layercamImage : artifacts.disc_roi_image}
                alt={
                  xaiMode === "layercam"
                    ? "LayerCAM heatmap over the optic-disc ROI"
                    : "Raw optic-disc ROI"
                }
                label={
                  xaiMode === "layercam"
                    ? "LayerCAM Feature Activation Map"
                    : "Raw ROI View"
                }
              />
            </div>

            <div className="flex items-center gap-3 rounded-xl border border-slate-200 bg-white p-4 text-xs text-slate-600">
              <span>Cooler activation</span>
              <div className="h-2 flex-1 rounded-full bg-gradient-to-r from-blue-500 via-yellow-400 to-red-600" />
              <span>Stronger contribution</span>
            </div>
          </div>
        )}

        {activeTab === "fusion" && (
          <div className="grid gap-6 lg:grid-cols-[0.85fr_1.15fr]">
            <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
              <p className="text-xs font-semibold uppercase tracking-widest text-slate-500">
                Fused Decision
              </p>
              <h3 className="mt-2 text-2xl font-bold text-slate-950">
                {diagnosis.risk_level ?? "Indeterminate"} Risk
              </h3>
              <div className="mt-6 flex items-end justify-between">
                <span className="text-sm text-slate-500">Reliability score</span>
                <span className="text-3xl font-bold tabular-nums text-blue-700">
                  {reliability.toFixed(0)}%
                </span>
              </div>
              <div className="mt-3 h-3 overflow-hidden rounded-full bg-slate-100">
                <div
                  className="h-full rounded-full bg-gradient-to-r from-blue-500 to-indigo-600"
                  style={{ width: `${reliability}%` }}
                />
              </div>
              <div className="mt-6 rounded-xl border border-slate-200 bg-slate-50 p-4">
                <p className="text-sm font-semibold text-slate-800">
                  {fusion.decision_status ?? "Decision status unavailable"}
                </p>
                <p className="mt-2 text-sm leading-6 text-slate-600">
                  {fusion.decision_explanation ??
                    "No fusion explanation was supplied."}
                </p>
              </div>
            </div>

            <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
              <h3 className="font-semibold text-slate-900">
                Referral & Clinical Recommendations
              </h3>
              <ol className="mt-4 space-y-3">
                {recommendations.map((recommendation, index) => (
                  <li
                    key={`${index}-${recommendation.slice(0, 24)}`}
                    className="flex gap-3 rounded-xl bg-slate-50 p-4 text-sm leading-6 text-slate-700"
                  >
                    <span className="flex h-6 w-6 shrink-0 items-center justify-center rounded-full bg-blue-100 text-xs font-bold text-blue-700">
                      {index + 1}
                    </span>
                    <span>{recommendation}</span>
                  </li>
                ))}
              </ol>
            </div>
          </div>
        )}
      </div>
    </section>
  );
}
