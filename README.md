---
title: Crop Doctor
emoji: 🌿
colorFrom: green
colorTo: emerald
sdk: docker
app_port: 7860
pinned: false
---

# 🌿 Crop Doctor

Upload a photo of a crop leaf → an **EfficientNet-B0** model classifies it into one of
**38 disease/healthy classes**, then a **Groq LLM** explains how to verify the disease,
its consequences, precautions, and treatment.

## Architecture

```
Leaf image ──▶ FastAPI /diagnose ──▶ EfficientNet-B0 ──▶ top-3 predictions
                                                              │
                        crop + disease ──▶ FastAPI /advice ──▶ Groq LLM
                                                              │
                                     verify · consequences · precautions · cure
```

A single FastAPI app serves both the JSON API and the web UI (`frontend/index.html`),
so frontend and backend deploy together in one container.

## Endpoints

| Method | Path        | Purpose                                             |
|--------|-------------|-----------------------------------------------------|
| GET    | `/`         | Web UI                                              |
| POST   | `/diagnose` | Multipart image upload → top-3 disease predictions  |
| POST   | `/advice`   | `{crop, disease}` → LLM guidance (4 sections)       |
| GET    | `/health`   | Status + whether the LLM key is configured          |

## Environment variables

| Variable        | Required | Default              | Notes                                    |
|-----------------|----------|----------------------|------------------------------------------|
| `GROQ_API_KEY`  | Yes*     | —                    | Set as a **Space secret**, never in code |
| `GROQ_MODEL`    | No       | `openai/gpt-oss-20b` | Any current Groq production model        |

\* `/diagnose` works without it; `/advice` needs it.

## Run locally

```bash
pip install -r requirements.txt
export GROQ_API_KEY=your_key_here          # Windows: set GROQ_API_KEY=your_key_here
uvicorn src.main:app --reload --port 7860
# open http://localhost:7860
```

## Deploy to Hugging Face Spaces (Docker)

1. Create a new **Space** → SDK: **Docker** → **Blank**.
2. Push this repo to the Space. The raw dataset is git-ignored; only the code,
   `classes.json`, and `best_crop_doctor_model.pth` (~16 MB) are needed.
   The model must be tracked with **Git LFS** (HF rejects non-LFS files > 10 MB):
   ```bash
   git init
   git lfs install
   git lfs track "*.pth"          # writes .gitattributes
   git add .gitattributes
   git add .
   git commit -m "Crop Doctor: classifier + Groq guidance"
   git remote add origin https://huggingface.co/spaces/<user>/<space-name>
   git push origin main
   ```
3. In the Space: **Settings → Variables and secrets → New secret**
   → name `GROQ_API_KEY`, value = your (regenerated) Groq key.
   (Optional: add `GROQ_MODEL` to override the default LLM.)
4. The Space builds from the `Dockerfile` and launches on port 7860.

> **Tip:** You can also skip the CLI — create the Space in the browser, then drag
> the files into the **Files** tab. Upload `best_crop_doctor_model.pth` last; the
> web uploader stores large files in LFS automatically.

## Free-tier resource usage

Designed to run on the **free Hugging Face CPU Basic** hardware (2 vCPU · 16 GB RAM · no GPU):

- **CPU-only PyTorch** — the Dockerfile installs torch/torchvision from the PyTorch CPU
  index, avoiding the multi-GB CUDA build. Final image is roughly **~1.5 GB** instead of ~5 GB+.
- **Low memory** — EfficientNet-B0 inference on CPU uses only a few hundred MB; a single
  uvicorn worker keeps RAM well under the 16 GB limit.
- **Small build context** — `.dockerignore` excludes the dataset, zips, and notebooks.
- **LLM runs off-box** — disease guidance is served by Groq's API, so no LLM weights are
  hosted here (only your free Groq API key is needed).

> Free CPU Spaces sleep after a period of inactivity and wake on the next visit — normal behavior.

## Notes

- **Model classes** come from `classes.json` (exact training order) — no parquet needed at runtime.
- LLM output is AI-generated guidance; confirm chemical treatments and dosages with a
  local agronomist / agricultural extension service before applying.
- Validation accuracy of the bundled model: **~96.85%** (EfficientNet-B0, 5 epochs).
