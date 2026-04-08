# -------------------------------
# 🧱 Base Image
# -------------------------------
FROM python:3.10-slim

# -------------------------------
# 📁 Set Working Directory
# -------------------------------
WORKDIR /app

# -------------------------------
# 📦 Copy Project Files
# -------------------------------
COPY . /app

# -------------------------------
# ⚙️ Install Dependencies
# -------------------------------
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir \
    fastapi \
    uvicorn \
    pydantic \
    openenv-core \
    openai

# -------------------------------
# 🌐 Expose Port (HF uses 7860)
# -------------------------------
EXPOSE 7860

# -------------------------------
# 🚀 Start Server
# -------------------------------
CMD ["python", "-m", "server.app"]