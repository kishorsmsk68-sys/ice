"""Opt-in synchronization of Ice task data and artifacts."""

from ice.cloud_sync.client import CloudSyncClient, CloudSyncError
from ice.cloud_sync.sync_service import upload_artifact

__all__ = ["CloudSyncClient", "CloudSyncError", "upload_artifact"]
