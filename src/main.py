"""
Crop Doctor API + web UI.

Flow:
  1. POST /diagnose  -> EfficientNet-B0 classifies the leaf image, returns top-3 diseases.
  2. POST /advice    -> Groq LLM explains how to verify the disease, its consequences,
                        precautions, and treatment for the given crop + disease.
  3. GET  /          -> serves the single-page frontend (frontend/index.html).

The Groq API key is read from the GROQ_API_KEY environment variable (set it as a
Hugging Face Space secret). It is never hardcoded.
"""

import io
import os
import json
import pathlib

import torch
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from PIL import Image
from torchvision import transforms

from .model import create_model

# --- Paths ---------------------------------------------------------------
ROOT = pathlib.Path(__file__).resolve().parent.parent  # project root
MODEL_PATH = os.environ.get("MODEL_PATH", str(ROOT / "best_crop_doctor_model.pth"))
CLASSES_PATH = os.environ.get("CLASSES_PATH", str(ROOT / "classes.json"))
FRONTEND_DIR = ROOT / "frontend"

# --- Groq config ---------------------------------------------------------
# Default to a current Groq production model. The older llama-3.x models were
# deprecated on Groq in June 2026; override with GROQ_MODEL if needed.
GROQ_MODEL = os.environ.get("GROQ_MODEL", "openai/gpt-oss-20b")
GROQ_API_KEY = os.environ.get("GROQ_API_KEY")

# --- App -----------------------------------------------------------------
app = FastAPI(title="Crop Doctor API")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- Load class list (index -> label), preserving training order ---------
with open(CLASSES_PATH, "r", encoding="utf-8") as f:
    CLASSES = json.load(f)
idx_to_class = {i: label for i, label in enumerate(CLASSES)}
num_classes = len(CLASSES)

# --- Load model ----------------------------------------------------------
model = create_model(num_classes=num_classes, pretrained=False)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.to(device)
model.eval()

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

print(f"--- Crop Doctor loaded: {num_classes} classes on {device} ---")


# --- Helpers -------------------------------------------------------------
def prettify(label: str):
    """'Tomato___Late_blight' -> ('Tomato', 'Late blight')."""
    crop, _, disease = label.partition("___")
    return crop.replace("_", " ").strip(), disease.replace("_", " ").strip()


# --- Schemas -------------------------------------------------------------
class AdviceRequest(BaseModel):
    crop: str
    disease: str


# --- Endpoints -----------------------------------------------------------
@app.post("/diagnose")
async def diagnose_disease(file: UploadFile = File(...)):
    """Classify a leaf image and return the top-3 predictions."""
    image_bytes = await file.read()
    try:
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid image file.")

    image_tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(image_tensor)
        probs = torch.nn.functional.softmax(output[0], dim=0)
        top_probs, top_idxs = torch.topk(probs, k=3)

    predictions = []
    for prob, idx in zip(top_probs.tolist(), top_idxs.tolist()):
        crop, disease = prettify(idx_to_class[idx])
        predictions.append({
            "crop": crop,
            "disease": disease,
            "is_healthy": disease.lower() == "healthy",
            "confidence": round(prob * 100, 2),
        })

    top = predictions[0]
    return {
        "crop": top["crop"],
        "disease": top["disease"],
        "is_healthy": top["is_healthy"],
        "confidence": top["confidence"],
        "top_predictions": predictions,
    }


@app.post("/advice")
async def disease_advice(req: AdviceRequest):
    """Ask the Groq LLM for verification / consequences / precautions / cure."""
    if not GROQ_API_KEY:
        raise HTTPException(
            status_code=503,
            detail="GROQ_API_KEY is not set. Add it as an environment variable / Space secret.",
        )

    # Import here so the app still boots (for /diagnose) even if groq isn't installed.
    from groq import Groq

    client = Groq(api_key=GROQ_API_KEY)

    if req.disease.lower() == "healthy":
        user_prompt = (
            f"A leaf image of {req.crop} was classified as HEALTHY. "
            f"Briefly reassure the grower and give short guidance for each section: "
            f"how to double-check the plant is truly healthy, what a healthy {req.crop} "
            f"should look like, good preventive practices, and general care tips."
        )
    else:
        user_prompt = (
            f"A crop disease classifier identified '{req.disease}' on a {req.crop} plant. "
            f"Provide practical guidance for a farmer for each section."
        )

    system_prompt = (
        "You are an agronomy assistant helping farmers understand a plant-disease "
        "diagnosis. Respond ONLY with a valid JSON object using exactly these keys: "
        '"verify", "consequences", "precautions", "cure". Each value is a concise '
        "plain-text paragraph (no markdown). In 'cure', when you mention chemical "
        "treatments, keep them general (type of fungicide/pesticide/practice) and add a "
        "short note to confirm specific products and dosages with a local agronomist or "
        "agricultural extension service before applying. Do not invent exact product "
        "names or dosages."
    )

    try:
        completion = client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.3,
            response_format={"type": "json_object"},
        )
        content = completion.choices[0].message.content
        data = json.loads(content)
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"LLM request failed: {e}")

    return {
        "crop": req.crop,
        "disease": req.disease,
        "verify": data.get("verify", ""),
        "consequences": data.get("consequences", ""),
        "precautions": data.get("precautions", ""),
        "cure": data.get("cure", ""),
        "disclaimer": (
            "AI-generated guidance. Confirm any chemical treatment and dosage with a "
            "local agronomist or agricultural extension service before applying."
        ),
    }


@app.get("/health")
def health():
    return {"status": "ok", "num_classes": num_classes, "llm_configured": bool(GROQ_API_KEY)}


# --- Frontend ------------------------------------------------------------
@app.get("/")
def index():
    return FileResponse(str(FRONTEND_DIR / "index.html"))


if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")
