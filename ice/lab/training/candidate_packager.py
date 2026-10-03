"""
ice/lab/training/candidate_packager.py
========================================
Packages a trained LoRA adapter directory into an immutable MODEL_CANDIDATE ZIP.

Bundle contents:
    adapter_model.safetensors   (or adapter_model.bin)
    adapter_config.json
    tokenizer_config.json
    special_tokens_map.json
    tokenizer.json              (optional)
    training_stats.json
    candidate_manifest.json
    README.txt

Properties:
  - Every file has a SHA-256 entry in candidate_manifest.json.
  - The manifest itself has a top-level candidate_sha256 over its content.
  - Timestamps inside the ZIP are zeroed → deterministic bytes for same content.
  - Base-model weights are NEVER included (adapter only).
  - Secrets are scanned before packaging.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
import uuid
import zipfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from ice.lab.export.scanner import SecretScanner
from ice.lab.training.config import Phase4TrainingConfig

CANDIDATE_SCHEMA_VERSION = "1.0"
COMPATIBLE_CANDIDATE_SCHEMA_VERSIONS = ["1.0"]

# Files that MUST be present in every MODEL_CANDIDATE
REQUIRED_ADAPTER_FILES = {
    "adapter_config.json",
    "candidate_manifest.json",
}

_SCANNER = SecretScanner()


# ---------------------------------------------------------------------------
# Manifest
# ---------------------------------------------------------------------------

@dataclass
class CandidateManifest:
    candidate_id: str
    candidate_type: str           # always "MODEL_CANDIDATE"
    schema_version: str
    base_model_id: str
    parent_champion_id: str
    created_at: str
    training_mode: str            # "QLoRA" | "LoRA"
    training_seed: int
    bundle_hash: str
    bundle_version: str
    training_stats: Dict[str, Any]
    validation_stats: Dict[str, Any]
    software_versions: Dict[str, str]
    file_checksums: Dict[str, str]
    lora_rank: int
    lora_alpha: int
    lora_target_modules: List[str]
    candidate_sha256: str = ""
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class CandidateBuildError(Exception):
    """Raised when packaging fails a policy check."""


# ---------------------------------------------------------------------------
# Packager
# ---------------------------------------------------------------------------

class ModelCandidatePackager:
    """
    Assembles an adapter directory + stats → MODEL_CANDIDATE ZIP.

    adapter_dir   : directory produced by PEFT/TRL after training
                    (must contain adapter_config.json)
    output_dir    : where to write the ZIP
    config        : Phase4TrainingConfig used during training
    training_stats: dict returned by the Colab training loop
    validation_stats: dict of validation metrics
    software_versions: {"transformers": "...", "peft": "...", "trl": "...", ...}
    parent_champion_id: ID of the Champion the candidate was trained from
    """

    def __init__(
        self,
        output_dir: str,
        config: Phase4TrainingConfig,
        parent_champion_id: str = "baseline",
    ) -> None:
        self._out = Path(output_dir)
        self._out.mkdir(parents=True, exist_ok=True)
        self._config = config
        self._parent_champion_id = parent_champion_id

    def package(
        self,
        adapter_dir: str,
        training_stats: Dict[str, Any],
        validation_stats: Dict[str, Any],
        software_versions: Optional[Dict[str, str]] = None,
    ) -> tuple[str, CandidateManifest]:
        """
        Returns (zip_path, manifest).
        Raises CandidateBuildError on policy violation.
        """
        adapter_path = Path(adapter_dir)
        if not adapter_path.exists():
            raise CandidateBuildError(f"Adapter directory not found: {adapter_dir}")

        # Collect adapter files (no base-model weights)
        files: Dict[str, bytes] = {}
        for fname in sorted(adapter_path.iterdir()):
            if fname.is_file() and not self._is_base_model_weight(fname.name):
                data = fname.read_bytes()
                # Secret scan on text files
                if fname.suffix in (".json", ".txt", ".py"):
                    scan = _SCANNER.scan_text(data.decode("utf-8", errors="replace"))
                    if not scan.clean:
                        raise CandidateBuildError(
                            f"Secret detected in {fname.name}: {scan.findings}"
                        )
                files[fname.name] = data

        if "adapter_config.json" not in files:
            raise CandidateBuildError(
                "adapter_config.json missing — this does not look like a PEFT adapter directory"
            )

        # Per-file checksums
        checksums = {name: self._sha256(data) for name, data in files.items()}

        # Training stats JSON
        stats_bytes = json.dumps(training_stats, indent=2).encode("utf-8")
        val_stats_bytes = json.dumps(validation_stats, indent=2).encode("utf-8")
        files["training_stats.json"] = stats_bytes
        checksums["training_stats.json"] = self._sha256(stats_bytes)

        # Build manifest
        candidate_id = str(uuid.uuid4())
        manifest = CandidateManifest(
            candidate_id=candidate_id,
            candidate_type="MODEL_CANDIDATE",
            schema_version=CANDIDATE_SCHEMA_VERSION,
            base_model_id=self._config.base_model_id,
            parent_champion_id=self._parent_champion_id,
            created_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            training_mode=self._config.training_mode,
            training_seed=self._config.training.seed,
            bundle_hash=self._config.bundle_hash,
            bundle_version=self._config.bundle_version,
            training_stats=training_stats,
            validation_stats=validation_stats,
            software_versions=software_versions or {},
            file_checksums=checksums,
            lora_rank=self._config.lora.r,
            lora_alpha=self._config.lora.lora_alpha,
            lora_target_modules=self._config.lora.target_modules,
        )

        manifest_bytes = json.dumps(manifest.to_dict(), indent=2).encode("utf-8")
        manifest.candidate_sha256 = self._sha256(manifest_bytes)
        manifest_bytes = json.dumps(manifest.to_dict(), indent=2).encode("utf-8")
        files["candidate_manifest.json"] = manifest_bytes

        # README
        files["README.txt"] = self._build_readme(candidate_id).encode("utf-8")

        # Write deterministic ZIP
        zip_name = f"ice_candidate_{candidate_id[:8]}.zip"
        zip_path = str(self._out / zip_name)
        self._write_zip(zip_path, files)

        return zip_path, manifest

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _is_base_model_weight(filename: str) -> bool:
        """Guard against accidentally including base-model weight files."""
        name = filename.lower()
        # Base model shards look like: model-00001-of-00002.safetensors
        # or pytorch_model.bin (for old-style non-adapter checkpoints)
        if "model-" in name and "of-" in name:
            return True
        if name == "pytorch_model.bin":
            return True
        if name.startswith("model.") and name.endswith(".safetensors"):
            return True
        return False

    @staticmethod
    def _sha256(data: bytes) -> str:
        return hashlib.sha256(data).hexdigest()

    @staticmethod
    def _write_zip(path: str, files: Dict[str, bytes]) -> None:
        with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for name in sorted(files.keys()):
                info = zipfile.ZipInfo(filename=name)
                info.date_time = (1980, 1, 1, 0, 0, 0)
                info.compress_type = zipfile.ZIP_DEFLATED
                zf.writestr(info, files[name])

    @staticmethod
    def _build_readme(candidate_id: str) -> str:
        return (
            f"ICE MODEL_CANDIDATE {candidate_id}\n"
            "====================================\n\n"
            "This ZIP contains a LoRA/QLoRA adapter ONLY.\n"
            "Base model weights are NOT included.\n\n"
            "To load on Windows:\n"
            "  from ice.lab.training.candidate_importer import ModelCandidateImporter\n"
            "  imp = ModelCandidateImporter()\n"
            "  candidate = imp.load('path/to/this.zip')\n\n"
            "The candidate MUST pass Phase 1 evaluation before any promotion.\n"
            "Do NOT merge the adapter into the base model manually.\n"
        )
