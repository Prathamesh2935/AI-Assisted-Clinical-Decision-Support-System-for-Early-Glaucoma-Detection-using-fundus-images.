# Glaucoma-CAD: Multi-Evidence Clinical Decision Support

A full-stack clinical decision support application for fundus image quality
assessment, optic-disc/cup segmentation, EfficientNet-V2-S classification,
cup-to-disc ratio estimation, trust-aware evidence fusion, LayerCAM
explainability, and downloadable clinical PDF reports.

> Clinical decision support only. This software is not an autonomous diagnostic
> device and must not be used without review by a qualified eye-care professional.

## Repository layout

```text
backend/
  app/
    explainability.py   # LayerCAM generation
    iqa.py              # Fundus image quality rules
    model_loader.py     # Safe checkpoint/model initialization
    pdf_generator.py    # Clinical ReportLab document
    pipeline.py         # Preprocessing, inference, fusion, artifacts
  main.py               # FastAPI application
  requirements.txt
  weights/              # Local model checkpoints
frontend/
  src/
    api/                # Typed API client and error handling
    components/         # Upload, dashboard, report, metadata, error boundary
  App.jsx
  main.jsx
```

## Backend setup

Python 3.11 or 3.12 is recommended. Create an isolated environment and install
the pinned dependencies:

```bash
cd glaucoma-cad-system/backend
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

For CUDA, install the PyTorch build that matches the deployment platform from
<https://pytorch.org/> before installing the remaining requirements.

Start the API:

```bash
python -m uvicorn main:app --host 127.0.0.1 --port 8000
```

Interactive API documentation is available at `http://127.0.0.1:8000/docs` in
non-production environments.

Copy `backend/.env.example` to `backend/.env` to override settings. CORS origins
use JSON-array syntax.

## Frontend setup

```bash
cd glaucoma-cad-system/frontend
npm install
npm run dev
```

Open `http://localhost:5173`. The Vite development server proxies `/api` to
`http://127.0.0.1:8000`.

Create an optimized production bundle with:

```bash
npm run build
npm run preview
```

## API workflow

1. `POST /api/analyze` with a multipart JPEG, PNG, or TIFF image and optional
   patient metadata.
2. Review the returned IQA status. Rejected images do not proceed to inference.
3. For a completed result, send the JSON payload to
   `POST /api/generate-pdf` to generate and download the clinical report.
4. `GET /api/health` reports model readiness and the active inference device.

## Clinical and dataset limitations

- The API runs a fundus validation gate before inference. Images that do not
  show a retinal red/orange spectrum, retinal texture, and active field are
  rejected with `INVALID IMAGE TYPE: ... Please upload a proper Retinal Fundus
  Image.`
- The configured IQA policy evaluates the active retinal region while excluding
  solid black borders. Images must be at least 300×300, with Laplacian variance
  ≥ 30, mean brightness 25–215, and RMS contrast ≥ 12. Accepted images are resized
  internally to 512×512 for segmentation.
- Heatmaps are model-attribution visualizations, not anatomical measurements or
  proof of disease.
- Model performance must be validated on a source-stratified, leakage-free test
  set and calibrated for the intended clinical population before deployment.
- Production use additionally requires authentication, authorization, encrypted
  transport, audit logging, retention controls, monitoring, and regulatory review.
