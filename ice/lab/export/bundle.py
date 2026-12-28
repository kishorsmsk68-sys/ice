"""
ice/lab/export/bundle.py
=========================
Training-bundle builder for the Windows → Google Colab pipeline.

A bundle is a deterministic, versioned ZIP file containing:

    dataset.jsonl           — validated training examples (GOLD + ACCEPTABLE)
    manifest.json           — bundle identity, version, hashes, statistics
    schema.json             — field schema and version compatibility matrix
    lineage.jsonl           — full trajectory → example provenance chain
    stats.json              — per-partition counts, quality histograms
    training_config.json    — recommended training hyper-params (constants, NOT auto-tuned)
    README.txt              — human-readable import instructions

RULES:
  - HIDDEN_FINAL data NEVER enters the bundle.
  - REGRESSION data NEVER enters the bundle as positive training examples.
  - Secrets / credentials NEVER enter the bundle (scanner check on every example).
  - Every file inside the ZIP has its SHA-256 stored in manifest.json.
  - The outer manifest.json itself has a bundle-level SHA-256 over its content.
  - Bundle generation is deterministic: given the same inputs it produces
    byte-for-byte identical ZIP entries (timestamps zeroed).
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import time
import uuid
import zipfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

from ice.lab.data.replay_buffer import DatasetExample
from ice.lab.export.scanner import SecretScanner

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

BUNDLE_SCHEMA_VERSION = "1.0"
COMPATIBLE_SCHEMA_VERSIONS = ["1.0"]

FORBIDDEN_PARTITIONS = {"hidden_final", "regression"}

_SCANNER = SecretScanner()


# ---------------------------------------------------------------------------
# Manifest dataclass
# ---------------------------------------------------------------------------

@dataclass
class BundleManifest:
    bundle_id: str
    bundle_version: str
    schema_version: str
    created_at: str
    created_by: str                 # machine hostname
    source_windows_path: str
    dataset_example_count: int
    partition_counts: Dict[str, int]
    quality_stats: Dict[str, Any]
    file_checksums: Dict[str, str]  # filename → sha256
    lineage_entry_count: int
    bundle_sha256: str = ""         # filled after all files are written
    compatible_schema_versions: List[str] = field(
        default_factory=lambda: list(COMPATIBLE_SCHEMA_VERSIONS)
    )
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Builder
# ---------------------------------------------------------------------------

class TrainingBundleBuilder:
    """
    Assembles and packages a training bundle from accepted DatasetExamples.

    Usage::

        builder = TrainingBundleBuilder(output_dir="D:/ICE/bundles")
        bundle_path, manifest = builder.build(
            examples=gold_examples,
            lineage_entries=lineage_entries,
            bundle_version="v0001",
        )
    """

    def __init__(
        self,
        output_dir: str,
        hidden_task_ids: Optional[Set[str]] = None,
        regression_task_ids: Optional[Set[str]] = None,
        min_examples: int = 0,
        min_task_families: int = 0,
        min_examples_per_family: int = 0,
    ) -> None:
        self._out = Path(output_dir)
        self._out.mkdir(parents=True, exist_ok=True)
        self._hidden = hidden_task_ids or set()
        self._regression = regression_task_ids or set()
        self._min_examples = min_examples
        self._min_task_families = min_task_families
        self._min_examples_per_family = min_examples_per_family

    # ------------------------------------------------------------------
    # Public entry point
    # ------------------------------------------------------------------

    def build(
        self,
        examples: List[DatasetExample],
        lineage_entries: List[Dict[str, Any]],
        bundle_version: str = "v0001",
        training_config: Optional[Dict[str, Any]] = None,
    ) -> tuple[str, BundleManifest]:
        """
        Returns (zip_path, manifest).
        Raises BundleBuildError on any policy violation.
        """
        # ---- Final QC pass ------------------------------------------------
        approved = self._final_qc(examples)

        # ---- Assemble in-memory files ------------------------------------
        dataset_jsonl = self._build_dataset(approved)
        lineage_jsonl = self._build_lineage(lineage_entries)
        schema_json = self._build_schema()
        stats_json = self._build_stats(approved)
        config_json = json.dumps(
            training_config or self._default_training_config(), indent=2
        )
        readme = self._build_readme(bundle_version)

        # ---- Compute per-file SHA-256 ------------------------------------
        files: Dict[str, bytes] = {
            "dataset.jsonl":        dataset_jsonl.encode("utf-8"),
            "lineage.jsonl":        lineage_jsonl.encode("utf-8"),
            "schema.json":          schema_json.encode("utf-8"),
            "stats.json":           stats_json.encode("utf-8"),
            "training_config.json": config_json.encode("utf-8"),
            "README.txt":           readme.encode("utf-8"),
        }
        checksums = {name: self._sha256(data) for name, data in files.items()}

        # ---- Build manifest -------------------------------------------
        bundle_id = str(uuid.uuid4())
        try:
            import socket
            host = socket.gethostname()
        except Exception:
            host = "unknown"

        partition_counts: Dict[str, int] = {}
        for ex in approved:
            partition_counts[ex.partition] = partition_counts.get(ex.partition, 0) + 1

        quality_scores = [ex.quality_score for ex in approved]
        quality_stats = {
            "count": len(quality_scores),
            "min": min(quality_scores) if quality_scores else 0.0,
            "max": max(quality_scores) if quality_scores else 0.0,
            "mean": (sum(quality_scores) / len(quality_scores)) if quality_scores else 0.0,
        }

        manifest = BundleManifest(
            bundle_id=bundle_id,
            bundle_version=bundle_version,
            schema_version=BUNDLE_SCHEMA_VERSION,
            created_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            created_by=host,
            source_windows_path=str(self._out),
            dataset_example_count=len(approved),
            partition_counts=partition_counts,
            quality_stats=quality_stats,
            file_checksums=checksums,
            lineage_entry_count=len(lineage_entries),
        )

        manifest_bytes = json.dumps(manifest.to_dict(), indent=2).encode("utf-8")
        manifest.bundle_sha256 = self._sha256(manifest_bytes)
        # Re-serialise with bundle_sha256 filled in
        manifest_bytes = json.dumps(manifest.to_dict(), indent=2).encode("utf-8")
        files["manifest.json"] = manifest_bytes

        # ---- Write deterministic ZIP ------------------------------------
        bundle_name = f"ice_training_bundle_{bundle_version}.zip"
        zip_path = str(self._out / bundle_name)
        self._write_zip(zip_path, files)

        return zip_path, manifest

    # ------------------------------------------------------------------
    # Final QC
    # ------------------------------------------------------------------

    def _final_qc(self, examples: List[DatasetExample]) -> List[DatasetExample]:
        approved: List[DatasetExample] = []
        task_families: Dict[str, int] = {}
        for ex in examples:
            # Hard block: forbidden partitions
            if ex.partition in FORBIDDEN_PARTITIONS or ex.task_id in self._hidden:
                raise BundleBuildError(
                    f"HIDDEN/REGRESSION leakage: example {ex.example_id!r} "
                    f"from partition={ex.partition!r} task={ex.task_id!r}"
                )
            if ex.task_id in self._regression:
                raise BundleBuildError(
                    f"REGRESSION leakage: example {ex.example_id!r} "
                    f"task={ex.task_id!r} is a protected regression anchor"
                )
            # Secret scan
            scan = _SCANNER.scan_object(asdict(ex))
            if not scan.clean:
                raise BundleBuildError(
                    f"Secret detected in example {ex.example_id!r}: {scan.findings}"
                )
            
            # Count for diversity
            category = ex.task_id.split('_')[0] if '_' in ex.task_id else ex.task_id
            task_families[category] = task_families.get(category, 0) + 1
            approved.append(ex)

        # Enforce Gates if configured
        if self._min_examples > 0 and len(approved) < self._min_examples:
            raise BundleBuildError(f"Dataset too small: {len(approved)} examples < minimum {self._min_examples}.")
        
        if self._min_task_families > 0 and len(task_families) < self._min_task_families:
            raise BundleBuildError(f"Task diversity too low: {len(task_families)} task families < minimum {self._min_task_families}.")
            
        if self._min_examples_per_family > 0:
            for family, count in task_families.items():
                if count < self._min_examples_per_family:
                    raise BundleBuildError(f"Task family '{family}' has too few examples: {count} < minimum {self._min_examples_per_family}.")

        return approved

    # ------------------------------------------------------------------
    # File builders
    # ------------------------------------------------------------------

    def _build_dataset(self, examples: List[DatasetExample]) -> str:
        lines = [json.dumps(asdict(ex)) for ex in examples]
        return "\n".join(lines)

    def _build_lineage(self, entries: List[Dict[str, Any]]) -> str:
        return "\n".join(json.dumps(e) for e in entries)

    def _build_schema(self) -> str:
        schema = {
            "version": BUNDLE_SCHEMA_VERSION,
            "compatible_with": COMPATIBLE_SCHEMA_VERSIONS,
            "dataset_example_fields": [
                "example_id", "trajectory_id", "task_id", "candidate_id",
                "experiment_id", "partition", "stored_at", "quality_score",
                "success", "action_types", "failure_code", "lineage",
            ],
            "required_fields": [
                "example_id", "trajectory_id", "task_id", "quality_score",
                "success", "action_types",
            ],
        }
        return json.dumps(schema, indent=2)

    def _build_stats(self, examples: List[DatasetExample]) -> str:
        by_partition: Dict[str, int] = {}
        success_count = 0
        for ex in examples:
            by_partition[ex.partition] = by_partition.get(ex.partition, 0) + 1
            if ex.success:
                success_count += 1
        stats = {
            "total_examples": len(examples),
            "success_examples": success_count,
            "failure_examples": len(examples) - success_count,
            "by_partition": by_partition,
        }
        return json.dumps(stats, indent=2)

    def _default_training_config(self) -> Dict[str, Any]:
        # NOTE: These are DOCUMENTATION-ONLY constants.
        # They are NOT applied automatically. Future Phase 4 Colab training
        # will read these as a starting-point suggestion only.
        return {
            "NOTE": "These are suggested starting values for Phase 4 training. "
                    "They are NOT applied automatically by this bundle.",
            "FUTURE_PHASE": "Phase 4 (LoRA/QLoRA) will consume this bundle.",
            "suggested_batch_size": 4,
            "suggested_max_seq_len": 2048,
            "suggested_epochs": 1,
            "gradient_checkpointing": True,
        }

    def _build_readme(self, version: str) -> str:
        return (
            f"ICE Training Bundle {version}\n"
            "================================\n\n"
            "Contents:\n"
            "  dataset.jsonl         - Validated training examples\n"
            "  manifest.json         - Bundle identity and checksums\n"
            "  schema.json           - Field definitions and version compatibility\n"
            "  lineage.jsonl         - Full provenance chain\n"
            "  stats.json            - Dataset statistics\n"
            "  training_config.json  - Suggested (NOT automatic) training parameters\n\n"
            "Import in Colab:\n"
            "  from ice.lab.export.colab_importer import ColabBundleImporter\n"
            "  importer = ColabBundleImporter()\n"
            "  bundle = importer.load('/content/drive/MyDrive/bundles/"
            f"ice_training_bundle_{version}.zip')\n\n"
            "IMPORTANT:\n"
            "  - Verify checksums before training.\n"
            "  - Do NOT train on REGRESSION or HIDDEN_FINAL data.\n"
            "  - This bundle contains NO model weights.\n"
            "  - Phase 4 (LoRA/QLoRA) is NOT part of this bundle.\n"
        )

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------

    @staticmethod
    def _sha256(data: bytes) -> str:
        return hashlib.sha256(data).hexdigest()

    @staticmethod
    def _write_zip(path: str, files: Dict[str, bytes]) -> None:
        """
        Write a deterministic ZIP: file entries are sorted alphabetically,
        timestamps are zeroed so byte-identical inputs → byte-identical ZIPs.
        """
        with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for name in sorted(files.keys()):
                info = zipfile.ZipInfo(filename=name)
                info.date_time = (1980, 1, 1, 0, 0, 0)  # zero timestamp
                info.compress_type = zipfile.ZIP_DEFLATED
                zf.writestr(info, files[name])


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------

class BundleBuildError(Exception):
    """Raised when a policy violation prevents bundle creation."""
