import { LockKeyhole, Stethoscope, UserRound } from "lucide-react";

const FIELD_CLASS = "clinical-input";

export default function PatientMetadataForm({ metadata, onChange, disabled = false }) {
  const updateField = (event) => {
    const { name, value } = event.target;
    onChange({ ...metadata, [name]: value });
  };

  return (
    <section aria-labelledby="patient-metadata-heading">
      <div className="mb-4 flex items-start gap-3">
        <span className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl bg-blue-50 text-blue-700">
          <UserRound className="h-4 w-4" aria-hidden="true" />
        </span>
        <div>
          <h2 id="patient-metadata-heading" className="font-bold text-slate-900">
            Patient Metadata
          </h2>
          <p className="text-xs text-slate-500">Optional fields for report traceability</p>
        </div>
      </div>

      <div className="grid grid-cols-2 gap-3">
        <label>
          <span className="clinical-label">Patient ID</span>
          <input
            className={FIELD_CLASS}
            name="patient_id"
            value={metadata.patient_id}
            onChange={updateField}
            maxLength={64}
            autoComplete="off"
            disabled={disabled}
            placeholder="e.g. P-10482"
          />
        </label>
        <label>
          <span className="clinical-label">Eye</span>
          <select
            className={FIELD_CLASS}
            name="eye"
            value={metadata.eye}
            onChange={updateField}
            disabled={disabled}
          >
            <option value="UNKNOWN">Unknown</option>
            <option value="OD">OD — Right</option>
            <option value="OS">OS — Left</option>
            <option value="OU">OU — Both</option>
          </select>
        </label>
        <label className="col-span-2">
          <span className="clinical-label">Patient name</span>
          <input
            className={FIELD_CLASS}
            name="patient_name"
            value={metadata.patient_name}
            onChange={updateField}
            maxLength={120}
            autoComplete="off"
            disabled={disabled}
            placeholder="Optional"
          />
        </label>
        <label>
          <span className="clinical-label">Date of birth</span>
          <input
            className={FIELD_CLASS}
            type="date"
            name="date_of_birth"
            value={metadata.date_of_birth}
            onChange={updateField}
            disabled={disabled}
          />
        </label>
        <label>
          <span className="clinical-label">Institution</span>
          <input
            className={FIELD_CLASS}
            name="institution"
            value={metadata.institution}
            onChange={updateField}
            maxLength={160}
            autoComplete="organization"
            disabled={disabled}
            placeholder="Clinic"
          />
        </label>
        <label className="col-span-2">
          <span className="clinical-label">Referring clinician</span>
          <span className="relative block">
            <Stethoscope
              className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-slate-400"
              aria-hidden="true"
            />
            <input
              className={`${FIELD_CLASS} pl-10`}
              name="referring_clinician"
              value={metadata.referring_clinician}
              onChange={updateField}
              maxLength={120}
              autoComplete="off"
              disabled={disabled}
              placeholder="Clinician name"
            />
          </span>
        </label>
      </div>

      <div className="mt-4 flex items-start gap-2 rounded-xl border border-slate-200 bg-slate-50 p-3 text-[11px] leading-5 text-slate-600">
        <LockKeyhole className="mt-0.5 h-3.5 w-3.5 shrink-0 text-slate-500" aria-hidden="true" />
        Patient information is sent only to the configured clinical backend and
        is not stored in browser local storage.
      </div>
    </section>
  );
}
