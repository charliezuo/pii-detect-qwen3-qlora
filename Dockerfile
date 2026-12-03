# syntax=docker/dockerfile:1
FROM debian:bookworm-slim AS llama-build
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential cmake ca-certificates unzip curl libssl-dev && \
    rm -rf /var/lib/apt/lists/*
ADD --checksum=sha256:c7c44dd00a41d2924bfb22c5964c2b5f6481609a802d83194c93b3fedab01726 \
    https://codeload.github.com/ggml-org/llama.cpp/zip/refs/tags/b12855 /tmp/llama.zip
RUN unzip -q /tmp/llama.zip -d /source && \
    cmake -S /source/llama.cpp-b12855 -B /build \
      -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON \
      -DGGML_NATIVE=OFF -DGGML_BACKEND_DL=ON -DGGML_CPU_ALL_VARIANTS=ON \
      -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
      -DLLAMA_BUILD_SERVER=ON && \
    cmake --build /build --target llama-server -j 2

FROM python:3.12-slim-bookworm
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates libstdc++6 libgomp1 && rm -rf /var/lib/apt/lists/* && \
    useradd --create-home --uid 1000 user && \
    mkdir -p /home/user/app /home/user/.cache/pii /tmp/gradio && \
    chown user:user /home/user/app /home/user/.cache/pii /tmp/gradio
COPY --from=llama-build /build/bin/ /opt/llama/
ENV LD_LIBRARY_PATH=/opt/llama \
    LLAMA_SERVER_EXECUTABLE=/opt/llama/llama-server \
    GRADIO_SERVER_NAME=0.0.0.0 \
    GRADIO_ANALYTICS_ENABLED=False \
    GRADIO_TEMP_DIR=/tmp/gradio \
    PII_CACHE_DIR=/home/user/.cache/pii \
    PII_ADAPTER_LOCAL_PATH=/opt/models/pii_v2_adapter.gguf \
    HF_HOME=/home/user/.cache/pii/huggingface \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PORT=7860
WORKDIR /home/user/app
COPY requirements-app.txt .
RUN python -m pip install --no-cache-dir -r requirements-app.txt
COPY --chown=user:user app.py .
COPY --chown=user:user src/pii_core.py src/app_presenter.py src/app_backend.py src/gradio_app.py ./src/
COPY --chown=user:user src/ettin_core.py src/ettin_policy.py src/ettin_backend.py src/deployment_app.py ./src/
COPY --chown=user:user src/ettin_process.py src/ettin_worker.py ./src/
COPY --chown=user:user configs/app_model.json ./configs/app_model.json
COPY --chown=user:user configs/ettin_deployment.json ./configs/ettin_deployment.json
COPY --chown=user:user reports/v2/cpu_tuned_report.json ./reports/v2/cpu_tuned_report.json
COPY --chown=user:user reports/ettin/deployment_selection_report.json ./reports/ettin/deployment_selection_report.json
COPY --chown=user:user deployment/model/ /opt/models/
USER user
EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:7860/config',timeout=3)"
CMD ["python", "app.py"]
