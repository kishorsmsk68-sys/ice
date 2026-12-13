FROM python:3.13-slim

WORKDIR /app

# Non-root user for container isolation
RUN useradd -m -u 10001 iceuser

COPY pyproject.toml ./
RUN pip install --no-cache-dir fastapi uvicorn pydantic pyyaml httpx

COPY brains ./brains
COPY ice_cloud ./ice_cloud

RUN mkdir -p /data && chown -R iceuser:iceuser /data /app
USER iceuser

ENV ICE_CLOUD_DB_PATH=/data/ice_cloud.db
ENV ICE_CLOUD_EMBEDDED_WORKER=1
EXPOSE 7860

CMD ["python", "-m", "ice_cloud.server"]
