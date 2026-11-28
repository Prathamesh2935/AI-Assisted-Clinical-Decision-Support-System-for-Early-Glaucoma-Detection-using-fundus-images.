# Glaucoma-CAD Frontend

React + Vite clinical dashboard for image upload, IQA feedback, multi-evidence
diagnostics, LayerCAM explainability, and clinical PDF generation.

## Local development

Start the FastAPI backend on port `8000`, then run:

```bash
npm install
npm run dev
```

Open `http://localhost:5173`. Vite proxies `/api` requests to
`http://127.0.0.1:8000` by default.

To use a different backend during development:

```bash
VITE_DEV_API_TARGET=https://clinical-api.example.test npm run dev
```

For a deployed frontend, set `VITE_API_BASE_URL` to the public API origin or
leave it empty when the frontend and API share an origin.

## Production build

```bash
npm run build
npm run preview
```

The static production output is written to `dist/`.

## Clinical workflow

1. Enter optional patient/report metadata.
2. Upload a JPEG, PNG, or TIFF fundus image (maximum 25 MB).
3. Run multi-evidence analysis and review IQA before interpreting results.
4. Inspect segmentation, CDR, classifier probabilities, trust fusion, and
   LayerCAM evidence.
5. Complete clinician sign-off, generate the PDF, and download the report.

The application does not persist patient data in browser local storage. It is
decision support only and does not provide an autonomous diagnosis.
