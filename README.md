# CullAndEdit — PHOTO · CULL · EDIT

Fully local, offline-first AI photo culling & editing pipeline for professional
wedding/portrait photographers. Culling (Aftershoot-equivalent) + personalized
editing profiles (Imagen-AI-equivalent), with **zero cloud dependency**. Learns a
photographer's editing style from their existing Lightroom Classic catalogs and
applies it to new shoots, delivering results via **XMP sidecars** that Lightroom
Classic reads on import.

## Architecture

```
frontend/            Electron + React + Vite shell (CSS Modules, Pure Graphite theme)
backend/             Python FastAPI service on port 8765 (all AI inference)
  app/
    config.py          Central settings + Pure Graphite palette tokens + XMP mapping
    providers.py       ONNX Runtime execution-provider fallback chain
    model_zoo.py       THE single place any model is referenced / loaded
    ingest/            Module 1 — ingestion & job model
    culling/           Module 2 — three-bucket culling
    training/          Module 3 — style training (ConvNeXt-Tiny, ONNX export)
    wb/                Module 4 — WB resolver + Layer 3 pixel refinement
    retouch/           Module 5 — AI retouching panel
    delivery/          Module 6 — XMP sidecar delivery contract
    llm/               Read-only post-run narration (quarantined)
  tests/             Unit + regression + end-to-end synthetic tests
models/              Local model weights (git-ignored; never fetched at runtime)
```

## Hard constraints (enforced in code)

- 100% local. No network calls at runtime. No telemetry.
- Never write to `.lrcat` (read-only catalog access only).
- Deterministic given the same models + inputs (global seed).
- ONNX Runtime provider fallback: **TensorRT → CUDA → DirectML → CoreML → CPU**.
- All model paths/loads centralized in `model_zoo.py`.
- LLM layer is read-only narration only — never touches develop settings or XMP.

## Delivery contract (Lightroom Classic)

Lightroom Classic does **not** re-read sidecars for already-cataloged photos.
Sidecars must exist **before** the fresh import of a job. See Module 6.

## Running the backend

```bash
cd backend
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --host 127.0.0.1 --port 8765
```

The service logs the selected ONNX execution provider at startup.
