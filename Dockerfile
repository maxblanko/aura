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
    pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cu124 --extra-index-url https://pypi.org/simple torch==2.4.1 torchvision==0.19.1 && \
    (pip install --no-cache-dir -r req_cloud.txt || true) && \
    pip install --no-cache-dir runpod fastapi uvicorn boto3 python-multipart pydantic-settings einops safetensors trimesh pygltflib usd-core scipy

# نسخ كامل كود المشروع
# TorchInductor cache inside the image (no /runpod-volume on RunPod without a Network Volume); FlashBoot snapshots it so warm boots skip recompiling the 4K studio kernels.
RUN mkdir -p /opt/noosura_cache/torch_cache /tmp/noosura_data && chmod -R 777 /opt/noosura_cache /tmp/noosura_data
ENV TORCHINDUCTOR_CACHE_DIR=/opt/noosura_cache/torch_cache
ENV TORCHINDUCTOR_FX_GRAPH_CACHE=1
ENV TORCHINDUCTOR_AUTOTUNE_LOCAL_CACHE=1

COPY . .

EXPOSE 8080

CMD ["python3", "-u", "-m", "noosura.backend.entrypoint"]
