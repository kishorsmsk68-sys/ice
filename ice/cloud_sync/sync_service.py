"""High-level artifact sync helpers."""

from __future__ import annotations

import mimetypes
from pathlib import Path
from typing import Any

from ice.cloud_sync.client import CloudSyncClient
from ice.cloud_sync.imagekit_client import upload_file


def upload_artifact(
    client: CloudSyncClient,
    task_id: str,
    file_path: str | Path,
    step_id: int | None = None,
    category: str = "artifacts",
    **metadata: Any,
) -> dict[str, Any]:
    path = Path(file_path)
    result = upload_file(client, path, f"/ice/tasks/{task_id}/{category}")
    record = client.record_artifact(
        task_id,
        result["fileId"],
        result["url"],
        step_id=step_id,
        file_path=result.get("filePath"),
        mime_type=mimetypes.guess_type(path.name)[0],
        size_bytes=path.stat().st_size,
        **metadata,
    )
    return {"imagekit": result, "database": record}
