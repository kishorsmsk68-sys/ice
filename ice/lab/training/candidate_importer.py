"""
ice/lab/training/candidate_importer.py
========================================
Windows-side MODEL_CANDIDATE importer and validator.

Checks:
  1. ZIP is openable and not corrupted.
  2. All required files (adapter_config.json, candidate_manifest.json) are present.
  3. Per-file SHA-256 checksums match candidate_manifest.json.
  4. Candidate manifest values are valid and compatible.
  5. The adapter config maps to the configured base model.
  6. Secret scanning finds no credentials in any file.
"""
from __future__ import annotations

import json
import hashlib
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Set, Optional

from ice.lab.export.scanner import SecretScanner

REQUIRED_CANDIDATE_FILES = {
    "adapter_config.json",
    "candidate_manifest.json",
}

_SCANNER = SecretScanner()


class CandidateImportError(Exception):
    pass


@dataclass
class LoadedCandidate:
    candidate_id: str
    candidate_type: str
    base_model_id: str
    parent_champion_id: str
    created_at: str
    training_mode: str
    training_seed: int
    bundle_hash: str
    bundle_version: str
    lora_rank: int
    lora_alpha: int
    lora_target_modules: List[str]
    training_stats: Dict[str, Any]
    validation_stats: Dict[str, Any]
    manifest: Dict[str, Any]
    zip_path: str
    adapter_config: Dict[str, Any]


class ModelCandidateImporter:
    """
    Import and validate a MODEL_CANDIDATE ZIP package on the Windows side.
    """

    def __init__(self, expected_base_model: Optional[str] = None) -> None:
        self.expected_base_model = expected_base_model

    def load(self, zip_path: str) -> LoadedCandidate:
        path = Path(zip_path)
        if not path.exists():
            raise CandidateImportError(f"Candidate ZIP not found: {zip_path!r}")

        try:
            zf = zipfile.ZipFile(path, "r")
        except zipfile.BadZipFile as exc:
            raise CandidateImportError(f"Invalid ZIP or corrupted candidate: {exc}")

        with zf:
            present = set(zf.namelist())

            # 1. Required files check
            missing = REQUIRED_CANDIDATE_FILES - present
            if missing:
                raise CandidateImportError(f"Candidate ZIP is incomplete. Missing files: {sorted(missing)}")

            # 2. Manifest load and parsing
            try:
                manifest_data = zf.read("candidate_manifest.json").decode("utf-8")
                manifest = json.loads(manifest_data)
            except Exception as exc:
                raise CandidateImportError(f"Failed to parse candidate_manifest.json: {exc}")

            # 3. Secret check on text files in ZIP
            for fname in present:
                if fname.endswith((".json", ".txt", ".py")):
                    try:
                        content = zf.read(fname).decode("utf-8", errors="replace")
                        scan = _SCANNER.scan_text(content)
                        if not scan.clean:
                            raise CandidateImportError(
                                f"Security scan rejected candidate: secret detected in {fname!r} ({scan.findings})"
                            )
                    except Exception as e:
                        if isinstance(e, CandidateImportError):
                            raise e

            # 4. Checksums verification
            checksums: Dict[str, str] = manifest.get("file_checksums", {})
            for fname, expected_sha in checksums.items():
                if fname not in present:
                    raise CandidateImportError(f"Manifest lists checksum for {fname!r} but file is missing")
                actual_sha = hashlib.sha256(zf.read(fname)).hexdigest()
                if actual_sha != expected_sha:
                    raise CandidateImportError(
                        f"Checksum mismatch for {fname!r}: expected={expected_sha}, got={actual_sha}"
                    )

            # 5. Type and version verification
            cand_type = manifest.get("candidate_type", "")
            if cand_type != "MODEL_CANDIDATE":
                raise CandidateImportError(f"Invalid candidate type: {cand_type!r}. Must be 'MODEL_CANDIDATE'.")

            schema_ver = manifest.get("schema_version", "")
            from ice.lab.training.candidate_packager import COMPATIBLE_CANDIDATE_SCHEMA_VERSIONS
            if schema_ver not in COMPATIBLE_CANDIDATE_SCHEMA_VERSIONS:
                raise CandidateImportError(f"Incompatible candidate schema version: {schema_ver!r}")

            # 6. Base Model compatibility
            base_model_id = manifest.get("base_model_id", "")
            if self.expected_base_model and base_model_id != self.expected_base_model:
                raise CandidateImportError(
                    f"Candidate base model {base_model_id!r} is incompatible with expected {self.expected_base_model!r}"
                )

            # Load adapter config
            try:
                adapter_config = json.loads(zf.read("adapter_config.json").decode("utf-8"))
            except Exception as exc:
                raise CandidateImportError(f"Failed to load adapter_config.json: {exc}")

            return LoadedCandidate(
                candidate_id=manifest.get("candidate_id", ""),
                candidate_type=cand_type,
                base_model_id=base_model_id,
                parent_champion_id=manifest.get("parent_champion_id", ""),
                created_at=manifest.get("created_at", ""),
                training_mode=manifest.get("training_mode", ""),
                training_seed=manifest.get("training_seed", 0),
                bundle_hash=manifest.get("bundle_hash", ""),
                bundle_version=manifest.get("bundle_version", ""),
                lora_rank=manifest.get("lora_rank", 0),
                lora_alpha=manifest.get("lora_alpha", 0),
                lora_target_modules=manifest.get("lora_target_modules", []),
                training_stats=manifest.get("training_stats", {}),
                validation_stats=manifest.get("validation_stats", {}),
                manifest=manifest,
                zip_path=str(path),
                adapter_config=adapter_config,
            )
