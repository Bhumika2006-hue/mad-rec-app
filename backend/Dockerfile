FROM python:3.11-slim
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 HF_HOME=/home/user/.cache/huggingface
RUN apt-get update && apt-get install -y --no-install-recommends libopenslide0 libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/* \
 && useradd -m -u 1000 user
WORKDIR /home/user/app
COPY backend/requirements.txt .
ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu
RUN pip install -r requirements.txt \
 && pip install torch torchvision --index-url ${TORCH_INDEX} \
 && pip install "transformers>=4.57" timm safetensors huggingface_hub pillow scipy pydicom nibabel openslide-python openslide-bin
COPY therapy ./therapy
COPY backend/app ./app
USER user
EXPOSE 7860
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "7860"]
