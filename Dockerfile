# Crop Doctor — Hugging Face Docker Space
# HF Spaces expect the app to listen on port 7860.
FROM python:3.11-slim

# System deps for pillow/torch runtime
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*

# Run as non-root (HF requirement)
RUN useradd -m -u 1000 user
USER user
ENV PATH="/home/user/.local/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1
WORKDIR /home/user/app

# Install Python deps first (better layer caching).
# Install CPU-only torch from PyTorch's CPU index as the PRIMARY source so pip does
# NOT pull the multi-GB CUDA build from PyPI — keeps the image small (free-tier friendly).
COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
        torch==2.3.1 torchvision==0.18.1 && \
    pip install --no-cache-dir -r requirements.txt

# Copy the app
COPY --chown=user src ./src
COPY --chown=user frontend ./frontend
COPY --chown=user classes.json .
COPY --chown=user best_crop_doctor_model.pth .

EXPOSE 7860

# GROQ_API_KEY is provided at runtime as a Space secret (never baked into the image)
CMD ["uvicorn", "src.main:app", "--host", "0.0.0.0", "--port", "7860"]
