FROM runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# تثبيت مكتبات النظام الأساسية للـ 3D والعمليات الهندسية
RUN apt-get update && apt-get install -y --no-install-recommends \
    git curl libgl1 libglib2.0-0 ninja-build \
    && rm -rf /var/lib/apt/lists/*

# نسخ وتثبيت مكتبات المشروع مرة واحدة أثناء بناء الصورة
COPY requirements.txt .
# إصلاح تعارض triton_key: حذف أي triton/torch قديم متعارض من الصورة الأساسية، ثم تثبيت
# PyTorch الرسمي المتوافق تماماً مع triton (torch 2.4.1 + triton 3.0.0) قبل باقي المكتبات
# حتى لا تتجاوزها تبعيات الحزم الأخرى. نستثني torch/torchvision/triton من req_cloud.txt.
RUN pip uninstall -y triton torch torchvision || true && \
    grep -vE '^(pyqt5|moderngl|polyscope|dearpygui|pyembree|cadquery-ocp|torch|torchvision|triton)(<|=|>|;|$)' requirements.txt > req_cloud.txt && \
    pip install --index-url https://download.pytorch.org/whl/cu124 --extra-index-url https://pypi.org/simple torch==2.4.1 torchvision==0.19.1 && \
    (pip install -r req_cloud.txt || true) && \
    pip install runpod fastapi uvicorn boto3 python-multipart pydantic-settings einops safetensors trimesh pygltflib usd-core scipy

# نسخ كامل كود المشروع
COPY . .

EXPOSE 8080

CMD ["python3", "-u", "-m", "noosura.backend.entrypoint"]
