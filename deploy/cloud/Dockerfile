FROM python:3.13-slim

WORKDIR /app

# Non-root user for container isolation
RUN useradd -m -u 10001 iceuser

COPY pyproject.toml ./
RUN pip install --no-cache-dir fastapi uvicorn pydantic pyyaml httpx

# Install lightweight Sculta (~1.7 MB pure-Rust headless 3D engine) for cloud CAD/GLB jobs
RUN python -c "import tarfile, urllib.request; url='https://github.com/wrong-nebula/sculta/releases/download/v0.4.7/sculta-linux-x86_64-musl.tar.gz'; urllib.request.urlretrieve(url, '/tmp/sculta.tar.gz'); tarfile.open('/tmp/sculta.tar.gz', 'r:gz').extractall('/usr/local/bin')" \
    && chmod +x /usr/local/bin/sculta \
    && rm -f /tmp/sculta.tar.gz

COPY brains ./brains
COPY ice_cloud ./ice_cloud

RUN mkdir -p /data && chown -R iceuser:iceuser /data /app
USER iceuser

ENV ICE_CLOUD_DB_PATH=/data/ice_cloud.db
ENV ICE_CLOUD_EMBEDDED_WORKER=1
EXPOSE 7860

CMD ["python", "-m", "ice_cloud.server"]
