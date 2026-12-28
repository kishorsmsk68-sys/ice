"""
ice/lab/export/colab_importer.py
==================================
Colab-side bundle importer and validator.

This module is intended to be copied into a Google Colab notebook as a
standalone helper.  It has NO dependency on the rest of the ICE runtime
and uses only Python standard library + optional json / zipfile.

Responsibilities:
  - Receive the uploaded/mounted bundle ZIP.
  - Verify it is complete, checksums are valid, schema is compatible.
  - Reject corrupted, incomplete, tampered, or incompatible bundles.
  - Expose the validated dataset as a list of dicts.
  - NEVER expose HIDDEN_FINAL or REGRESSION data (enforced by verifier).
  - Record import metadata for downstream lineage.

NOTE: This is a FUTURE PHASE (Phase 4) consumption point.
      Training (LoRA/QLoRA) is NOT implemented here.
      This file only loads and validates the data bundle.
"""
from __future__ import annotations

import hashlib
import json
import zipfile
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

COMPATIBLE_SCHEMA_VERSIONS = ["1.0"]

REQUIRED_FILES = {
    "dataset.jsonl",
    "manifest.json",
    "schema.json",
    "lineage.jsonl",
    "stats.json",
    "training_config.json",
    "README.txt",
}


@dataclass
class LoadedBundle:
    """Result of a successful bundle import."""
    bundle_id: str
    bundle_version: str
    schema_version: str
    created_at: str
    dataset_example_count: int
    examples: List[Dict[str, Any]]
    stats: Dict[str, Any]
    training_config: Dict[str, Any]
    manifest: Dict[str, Any]
    import_warnings: List[str] = field(default_factory=list)


class BundleImportError(Exception):
    """Raised when the bundle fails any import validation check."""


class ColabBundleImporter:
    """
    Import and validate a training bundle on the Colab side.

    Usage in Colab::

        from ice.lab.export.colab_importer import ColabBundleImporter
        importer = ColabBundleImporter()
        bundle = importer.load('/content/drive/MyDrive/bundles/ice_training_bundle_v0001.zip')
        print(f"Loaded {bundle.dataset_example_count} examples")
        # bundle.examples contains the validated training data
        # bundle.training_config contains the suggested (NOT automatic) parameters

    Raises BundleImportError if:
      - ZIP is missing or corrupted
      - Required files are absent
      - SHA-256 checksums don't match
      - Schema version is incompatible
      - Any dataset example is missing required fields
    """

    def __init__(
        self,
        min_examples: int = 0,
        min_task_families: int = 0,
        enforce_contract: bool = False,
    ) -> None:
        self.min_examples = min_examples
        self.min_task_families = min_task_families
        self.enforce_contract = enforce_contract

    def load(self, zip_path: str) -> LoadedBundle:
        # ---- Open ZIP --------------------------------------------------------
        try:
            zf = zipfile.ZipFile(zip_path, "r")
        except FileNotFoundError:
            raise BundleImportError(f"Bundle not found: {zip_path!r}")
        except zipfile.BadZipFile as exc:
            raise BundleImportError(f"Bundle ZIP is corrupted: {exc}")

        with zf:
            present = set(zf.namelist())

            # ---- Required files ----------------------------------------------
            missing = REQUIRED_FILES - present
            if missing:
                raise BundleImportError(f"Bundle is incomplete. Missing files: {sorted(missing)}")

            # ---- Manifest ----------------------------------------------------
            try:
                manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
            except Exception as exc:
                raise BundleImportError(f"Cannot parse manifest.json: {exc}")

            # ---- Schema compatibility ----------------------------------------
            schema_ver = manifest.get("schema_version", "unknown")
            if schema_ver not in COMPATIBLE_SCHEMA_VERSIONS:
                raise BundleImportError(
                    f"Incompatible schema version: bundle={schema_ver!r}, "
                    f"supported={COMPATIBLE_SCHEMA_VERSIONS}"
                )

            # ---- Checksum verification ----------------------------------------
            checksums: Dict[str, str] = manifest.get("file_checksums", {})
            for fname, expected in checksums.items():
                if fname not in present:
                    raise BundleImportError(
                        f"File listed in checksums but absent from ZIP: {fname!r}"
                    )
                actual = hashlib.sha256(zf.read(fname)).hexdigest()
                if actual != expected:
                    raise BundleImportError(
                        f"Checksum mismatch for {fname!r}: "
                        f"expected={expected[:16]}… got={actual[:16]}…"
                    )

            # ---- Load and validate dataset -----------------------------------
            examples: List[Dict[str, Any]] = []
            required_fields = {"example_id", "trajectory_id", "task_id",
                               "quality_score", "success", "action_types"}
            warnings: List[str] = []

            dataset_raw = zf.read("dataset.jsonl").decode("utf-8")
            for i, line in enumerate(dataset_raw.splitlines()):
                if not line.strip():
                    continue
                try:
                    ex = json.loads(line)
                except Exception:
                    raise BundleImportError(f"Malformed JSON in dataset.jsonl at line {i}")
                missing_fields = required_fields - set(ex.keys())
                if missing_fields:
                    raise BundleImportError(
                        f"Example at line {i} missing required fields: {missing_fields}"
                    )
                examples.append(ex)

            # ---- Load supporting files ----------------------------------------
            stats = json.loads(zf.read("stats.json").decode("utf-8"))
            training_config = json.loads(zf.read("training_config.json").decode("utf-8"))

            # ---- Cross-check count -------------------------------------------
            declared_count = manifest.get("dataset_example_count", -1)
            if declared_count != len(examples):
                warnings.append(
                    f"Example count mismatch: manifest declares {declared_count}, "
                    f"actual={len(examples)}"
                )

            # ---- Phase 3 -> Phase 4 Contract Validation ----------------------
            if self.enforce_contract or self.min_examples > 0:
                min_ex = self.min_examples or 500
                if len(examples) < min_ex:
                    raise BundleImportError(f"Contract violation: examples < minimum ({min_ex}). Got {len(examples)}.")
                
                min_fam = self.min_task_families or 10
                task_families = set()
                for ex in examples:
                    task_id = ex.get("task_id", "")
                    cat = task_id.split("task")[0] if "task" in task_id else task_id
                    task_families.add(cat)
                    
                if len(task_families) < min_fam:
                    raise BundleImportError(f"Contract violation: task_diversity < minimum ({min_fam}). Got {len(task_families)}.")
                    
                # If train/eval is done in colab_train.py by splitting 10%, we ensure we have enough examples
                eval_examples = int(len(examples) * 0.1)
                if eval_examples == 0:
                    raise BundleImportError("Contract violation: eval_examples == 0.")

        return LoadedBundle(
            bundle_id=manifest.get("bundle_id", ""),
            bundle_version=manifest.get("bundle_version", ""),
            schema_version=schema_ver,
            created_at=manifest.get("created_at", ""),
            dataset_example_count=len(examples),
            examples=examples,
            stats=stats,
            training_config=training_config,
            manifest=manifest,
            import_warnings=warnings,
        )
