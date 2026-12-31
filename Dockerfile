FROM python:3.15-slim AS build
WORKDIR /build
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"
RUN pip install --no-cache-dir --upgrade "pip>=25,<27" && \
    pip install --no-cache-dir torch==2.16.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu
COPY pyproject.toml README.md constraints-linux-cpu.txt ./
COPY visual_core visual_core
COPY visual_service visual_service
RUN pip install --no-cache-dir -c constraints-linux-cpu.txt 'setuptools>=84.1' '.[inference,ann]'

FROM python:3.15-slim AS runtime
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg tesseract-ocr tesseract-ocr-eng tesseract-ocr-deu libgomp1 && rm -rf /var/lib/apt/lists/* \
 && groupadd --gid 10001 visual && useradd --uid 10001 --gid 10001 --no-create-home visual \
 && mkdir -p /data /models && chown -R visual:visual /data /models
COPY --from=build /opt/venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH" VISUAL_DATA_DIR=/data VISUAL_MODEL_DIR=/models VISUAL_DEVICE=cpu \
    PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
USER visual
WORKDIR /data
EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/health',timeout=3)"
ENTRYPOINT ["visual"]
CMD ["serve","--host","0.0.0.0","--port","8080"]
