"""Single-container entrypoint for ICE Cloud 2.0 (HF Spaces / Render Free / Docker)."""

from __future__ import annotations

import os
import threading
import time

import uvicorn

from ice_cloud.api import create_app
from ice_cloud.jobs import JobStore
from ice_cloud.registry import BrainRegistry
from ice_cloud.worker import CloudWorker


def start_embedded_worker(store: JobStore, registry: BrainRegistry, stop_event: threading.Event) -> threading.Thread:
    """Run CloudWorker in a background daemon thread for single-container deployments."""
    worker = CloudWorker(store, registry)

    def _loop() -> None:
        while not stop_event.is_set():
            try:
                did_work = worker.process_once()
            except Exception:
                did_work = False
            if not did_work:
                stop_event.wait(0.5)

    t = threading.Thread(target=_loop, name="ice-cloud-worker", daemon=True)
    t.start()
    return t


def main() -> None:
    store = JobStore()
    registry = BrainRegistry()
    app = create_app(store=store, registry=registry)
    stop_event = threading.Event()
    if os.environ.get("ICE_CLOUD_EMBEDDED_WORKER", "1").strip().lower() in ("1", "true", "yes"):
        start_embedded_worker(store, registry, stop_event)
    port = int(os.environ.get("PORT", "7860"))
    try:
        uvicorn.run(app, host="0.0.0.0", port=port)
    finally:
        stop_event.set()


if __name__ == "__main__":
    main()
