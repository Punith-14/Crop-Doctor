"""
Crop Doctor — Streamlit app.

Single-process app (no separate backend):
  1. Upload a leaf image.
  2. EfficientNet-B0 classifies the crop + disease (top-3).
  3. A Groq LLM explains how to verify it, its consequences, precautions, and cure.

The Groq API key is read from Streamlit secrets (st.secrets["GROQ_API_KEY"]) or the
GROQ_API_KEY environment variable — never hardcoded.
"""

import os
import io
import json

import streamlit as st
import torch
from PIL import Image
from torchvision import transforms

from src.model import create_model

# --- Config --------------------------------------------------------------
MODEL_PATH = "best_crop_doctor_model.pth"
CLASSES_PATH = "classes.json"
GROQ_MODEL = os.environ.get("GROQ_MODEL", "openai/gpt-oss-20b")


def get_groq_key():
    """Prefer an env var (local); fall back to Streamlit secrets (Cloud).

    Env var is checked first so that running locally with GROQ_API_KEY set never
    touches st.secrets — accessing st.secrets with no secrets.toml renders a
    spurious "No secrets found" error in the app.
    """
    env_key = os.environ.get("GROQ_API_KEY")
    if env_key:
        return env_key
    try:
        return st.secrets["GROQ_API_KEY"]
    except Exception:
        return None


# --- Load model + classes (cached so it runs once) -----------------------
@st.cache_resource(show_spinner="Loading model…")
def load_model():
    with open(CLASSES_PATH, "r", encoding="utf-8") as f:
        classes = json.load(f)
    device = torch.device("cpu")
    model = create_model(num_classes=len(classes), pretrained=False)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.to(device)
    model.eval()
    tfm = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    return model, classes, tfm, device


def prettify(label):
    crop, _, disease = label.partition("___")
    return crop.replace("_", " ").strip(), disease.replace("_", " ").strip()


def predict(image, model, classes, tfm, device):
    tensor = tfm(image).unsqueeze(0).to(device)
    with torch.no_grad():
        probs = torch.nn.functional.softmax(model(tensor)[0], dim=0)
        top_probs, top_idxs = torch.topk(probs, k=3)
    out = []
    for p, i in zip(top_probs.tolist(), top_idxs.tolist()):
        crop, disease = prettify(classes[i])
        out.append({"crop": crop, "disease": disease,
                    "is_healthy": disease.lower() == "healthy",
                    "confidence": round(p * 100, 2)})
    return out


@st.cache_data(show_spinner=False)
def get_advice(crop, disease, model_name):
    """Ask Groq for guidance. Cached per (crop, disease) to avoid repeat calls."""
    key = get_groq_key()
    if not key:
        return None, "No GROQ_API_KEY configured."

    from groq import Groq
    client = Groq(api_key=key)

    if disease.lower() == "healthy":
        user_prompt = (
            f"A leaf image of {crop} was classified as HEALTHY. Reassure the grower and "
            f"give short guidance for each section: how to double-check the plant is truly "
            f"healthy, what a healthy {crop} should look like, good preventive practices, "
            f"and general care tips."
        )
    else:
        user_prompt = (
            f"A crop disease classifier identified '{disease}' on a {crop} plant. "
            f"Provide practical guidance for a farmer for each section."
        )

    system_prompt = (
        "You are an agronomy assistant helping farmers understand a plant-disease "
        "diagnosis. Respond ONLY with a valid JSON object using exactly these keys: "
        '"verify", "consequences", "precautions", "cure". Each value is a concise '
        "plain-text paragraph (no markdown). In 'cure', keep chemical treatments general "
        "(type of fungicide/pesticide/practice) and add a short note to confirm specific "
        "products and dosages with a local agronomist or agricultural extension service. "
        "Do not invent exact product names or dosages."
    )

    try:
        completion = client.chat.completions.create(
            model=model_name,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.3,
            response_format={"type": "json_object"},
        )
        return json.loads(completion.choices[0].message.content), None
    except Exception as e:
        return None, str(e)


# --- UI ------------------------------------------------------------------
st.set_page_config(page_title="Crop Doctor", page_icon="🌿", layout="centered")

st.title("🌿 Crop Doctor")
st.caption("Upload a leaf photo to diagnose the disease and get AI treatment guidance.")

model, classes, tfm, device = load_model()

uploaded = st.file_uploader("Upload a leaf image", type=["jpg", "jpeg", "png"])

if uploaded:
    image = Image.open(io.BytesIO(uploaded.read())).convert("RGB")
    st.image(image, caption="Uploaded leaf", use_column_width=True)

    preds = predict(image, model, classes, tfm, device)
    top = preds[0]

    # --- Diagnosis ---
    st.subheader("Diagnosis")
    c1, c2 = st.columns([3, 1])
    with c1:
        st.markdown(f"### {'✅ Healthy' if top['is_healthy'] else top['disease']}")
        st.write(f"**Crop:** {top['crop']}")
    with c2:
        st.metric("Confidence", f"{top['confidence']}%")

    with st.expander("Other possibilities"):
        for p in preds[1:]:
            st.write(f"{p['disease']} ({p['crop']}) — {p['confidence']}%")
            st.progress(min(int(p["confidence"]), 100))

    # --- AI guidance ---
    st.subheader("Guidance")
    with st.spinner("Getting treatment guidance…"):
        advice, err = get_advice(top["crop"], top["disease"], GROQ_MODEL)

    if err:
        st.warning(f"Treatment guidance unavailable: {err}")
    elif advice:
        g1, g2 = st.columns(2)
        with g1:
            st.markdown("#### 🔍 How to verify")
            st.write(advice.get("verify", ""))
            st.markdown("#### 🛡️ Precautions")
            st.write(advice.get("precautions", ""))
        with g2:
            st.markdown("#### ⚠️ Consequences")
            st.write(advice.get("consequences", ""))
            st.markdown("#### 💊 Treatment / Cure")
            st.write(advice.get("cure", ""))
        st.caption(
            "AI-generated guidance. Confirm any chemical treatment and dosage with a local "
            "agronomist or agricultural extension service before applying."
        )

st.markdown("---")
st.caption("EfficientNet-B0 · 38 classes · guidance by Groq LLM")
