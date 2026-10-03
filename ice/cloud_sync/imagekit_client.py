"""Direct ImageKit upload using short-lived Worker-issued credentials."""

from __future__ import annotations

import json
import mimetypes
import uuid
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from ice.cloud_sync.client import CloudSyncClient, CloudSyncError


def _multipart(fields: dict[str, str], file_path: Path) -> tuple[bytes, str]:
    boundary = f"----IceImageKit{uuid.uuid4().hex}"
    chunks: list[bytes] = []
    for name, value in fields.items():
        chunks.extend(
            [
                f"--{boundary}\r\n".encode(),
                f'Content-Disposition: form-data; name="{name}"\r\n\r\n'.encode(),
                str(value).encode(),
                b"\r\n",
            ]
        )
    content_type = mimetypes.guess_type(file_path.name)[0] or "application/octet-stream"
    chunks.extend(
        [
            f"--{boundary}\r\n".encode(),
            f'Content-Disposition: form-data; name="file"; filename="{file_path.name}"\r\n'.encode(),
            f"Content-Type: {content_type}\r\n\r\n".encode(),
            file_path.read_bytes(),
            b"\r\n",
            f"--{boundary}--\r\n".encode(),
        ]
    )
    return b"".join(chunks), f"multipart/form-data; boundary={boundary}"


def upload_file(client: CloudSyncClient, file_path: str | Path, folder: str) -> dict:
    path = Path(file_path)
    if not path.is_file():
        raise CloudSyncError(f"Artifact does not exist: {path}")
    auth = client.imagekit_auth()
    body, content_type = _multipart(
        {
            "fileName": path.name,
            "publicKey": auth["publicKey"],
            "token": auth["token"],
            "signature": auth["signature"],
            "expire": str(auth["expire"]),
            "folder": folder,
            "useUniqueFileName": "true",
        },
        path,
    )
    request = Request(
        "https://upload.imagekit.io/api/v1/files/upload",
        data=body,
        method="POST",
        headers={"Content-Type": content_type, "Accept": "application/json"},
    )
    try:
        with urlopen(request, timeout=60) as response:
            result = json.loads(response.read().decode("utf-8"))
    except (HTTPError, URLError, TimeoutError, json.JSONDecodeError) as exc:
        raise CloudSyncError(f"ImageKit upload failed: {path.name}: {exc}") from exc
    if not result.get("fileId") or not result.get("url"):
        raise CloudSyncError(f"ImageKit upload returned no file identity: {result}")
    return result
