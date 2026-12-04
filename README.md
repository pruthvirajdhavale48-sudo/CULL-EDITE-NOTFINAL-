# CullAndEdit — PHOTO · CULL · EDIT

## Per-photo Basic Settings

In Edit, open a Lightroom catalog folder and select a photo. The catalog photo dialog
shows Contrast, Highlights, Shadows, Whites, and Blacks when the photo has recorded
starting values. Move the controls for an approximate live preview, then choose
**Apply Basic Settings to Lightroom** to save the exact values. **Open image enhancement
reference** shows a separate tone treatment from the optional Learner image library;
it is visual guidance and does not invent slider values or train the Basic Tone model.
Close Lightroom Classic before writing to its catalog.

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

## Running the app

Run `npm start` from the repository root. Electron starts the interface and its local Python
backend together; no separate backend or dashboard terminal is needed. The backend binds to
loopback, and photo analysis runs on the machine. Install or bundle model weights before taking
the workstation offline.

```bash
npm run install:frontend   # one-time setup
npm start
```

The service logs the selected ONNX execution provider at startup.

After culling, results are written to the source Lightroom catalog (or as XMP sidecars
for folder-only jobs) and stay in the local job for review. AI recommendations are stored
separately from photographer decisions. Set `CULLEDIT_WRITE_CULL=0` to disable automatic
catalog/sidecar writing; the review screen can still send a saved cull to Lightroom.

**Export hardlink folders…** creates `KEEP`, `REVIEW`, and `REJECT`
folders at a chosen destination. Each photo is a filesystem hardlink to its original, so
the export uses no second copy of the image data. Choose a destination outside the source
shoot and on the same volume; the exporter refuses to overwrite conflicting files and
never changes the originals.
# CULL-EDITE-NOTFINAL-
