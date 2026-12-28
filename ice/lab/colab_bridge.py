"""
ice/lab/colab_bridge.py
=======================
Automated Google Colab Training Bridge & Orchestration.

Monitors the ICE reflection (reflexion) database and offline reasoning confidence.
When failure streaks accumulate, unhandled intents spike, or confidence deficit
exceeds thresholds:
  1. Packages latest training examples into a versioned bundle via TrainingBundleBuilder.
  2. Generates a standalone QLoRA fine-tuning Google Colab notebook.
  3. Generates 1-click Colab launch badge links (Markdown and HTML).
  4. Triggers webhooks / uploads the training bundle to Google Drive or cloud staging.

Provides both synchronous and asynchronous programmatic entry points:
  `check_and_trigger_training(min_new_examples=5)`
  `acheck_and_trigger_training(min_new_examples=5)`
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import shutil
import sqlite3
import threading
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union
from loguru import logger

from ice.lab.data.replay_buffer import DatasetExample, ReplayBuffer, make_example_id
from ice.lab.export.bundle import BundleManifest, TrainingBundleBuilder
from ice.lab.training.colab_generator import ColabNotebookGenerator


# ---------------------------------------------------------------------------
# Default Paths and Constants
# ---------------------------------------------------------------------------

DEFAULT_REFLEXION_DB_PATH = Path.home() / ".ice" / "reflexion_memory.db"
DEFAULT_BUNDLES_DIR = Path("D:/ice/data/bundles")
DEFAULT_NOTEBOOKS_DIR = Path("D:/ice/data/notebooks")


# ---------------------------------------------------------------------------
# Configuration & Assessment Dataclasses
# ---------------------------------------------------------------------------

@dataclass
class ColabBridgeConfig:
    """Configuration options for ColabBridge triggers and bundle generation."""
    reflection_db_path: Path = field(default_factory=lambda: DEFAULT_REFLEXION_DB_PATH)
    bundles_dir: Path = field(default_factory=lambda: DEFAULT_BUNDLES_DIR)
    notebooks_dir: Path = field(default_factory=lambda: DEFAULT_NOTEBOOKS_DIR)
    failure_threshold: int = 5
    confidence_deficit_threshold: float = 0.25
    unhandled_intent_threshold: int = 3
    target_confidence: float = 0.85
    min_new_examples: int = 5
    webhook_url: Optional[str] = None
    webhook_secret: Optional[str] = None
    upload_dir: Optional[str] = None
    github_repo: str = "project-ice/ice-lab"
    github_branch: str = "main"
    colab_notebook_name: str = "ice_qlora_training.ipynb"
    auto_generate_notebook: bool = True
    epochs: int = 1
    batch_size: int = 2
    learning_rate: float = 2e-4
    lora_r: int = 16
    lora_alpha: int = 32
    seed: int = 42

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["reflection_db_path"] = str(self.reflection_db_path)
        d["bundles_dir"] = str(self.bundles_dir)
        d["notebooks_dir"] = str(self.notebooks_dir)
        return d


@dataclass
class ReflectionAssessment:
    """Diagnostics and trigger metrics computed from the reflection database."""
    total_lessons: int = 0
    failure_streak: int = 0
    unhandled_intents: int = 0
    average_confidence: float = 1.0
    confidence_deficit: float = 0.0
    should_trigger: bool = False
    trigger_reasons: List[str] = field(default_factory=list)
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ColabTriggerResult:
    """Outcome of a check_and_trigger_training invocation."""
    triggered: bool
    reason: str
    bundle_path: Optional[str] = None
    bundle_manifest: Optional[Dict[str, Any]] = None
    notebook_path: Optional[str] = None
    colab_badge_url: Optional[str] = None
    colab_badge_markdown: Optional[str] = None
    colab_badge_html: Optional[str] = None
    webhook_sent: bool = False
    webhook_status_code: Optional[int] = None
    webhook_payload: Optional[Dict[str, Any]] = None
    uploaded_path: Optional[str] = None
    example_count: int = 0
    timestamp: str = ""
    assessment: Optional[ReflectionAssessment] = None

    def to_dict(self) -> Dict[str, Any]:
        res = asdict(self)
        if self.assessment:
            res["assessment"] = self.assessment.to_dict()
        return res


# ---------------------------------------------------------------------------
# ColabBridge Implementation
# ---------------------------------------------------------------------------

class ColabBridge:
    """
    Automated Bridge between local reflection / execution failures and
    Google Colab model fine-tuning pipeline.
    """

    def __init__(
        self,
        config: Optional[ColabBridgeConfig] = None,
        replay_buffer: Optional[ReplayBuffer] = None,
        bundle_builder: Optional[TrainingBundleBuilder] = None,
    ) -> None:
        self.config = config or ColabBridgeConfig()
        self.replay_buffer = replay_buffer
        self._custom_builder = bundle_builder

        # Ensure output directories exist
        Path(self.config.bundles_dir).mkdir(parents=True, exist_ok=True)
        Path(self.config.notebooks_dir).mkdir(parents=True, exist_ok=True)

        self._lock = threading.Lock()
        self._in_memory_failure_streak = 0
        self._in_memory_unhandled_intents: List[Dict[str, Any]] = []
        self.trigger_history: List[ColabTriggerResult] = []
        self.last_trigger_result: Optional[ColabTriggerResult] = None

    @property
    def bundle_builder(self) -> TrainingBundleBuilder:
        if self._custom_builder is not None:
            return self._custom_builder
        return TrainingBundleBuilder(output_dir=str(self.config.bundles_dir))

    # ------------------------------------------------------------------
    # Reflection Database Inspection
    # ------------------------------------------------------------------

    def check_reflection_health(self) -> ReflectionAssessment:
        """
        Inspect the SQLite reflexion database and evaluate whether failure streaks,
        confidence deficits, or unhandled intents exceed configured thresholds.
        """
        db_path = Path(self.config.reflection_db_path)
        total_lessons = 0
        max_evidence = 0
        avg_conf = 1.0
        db_unhandled = 0
        now = time.time()
        lessons_data: List[Dict[str, Any]] = []

        if db_path.exists():
            try:
                conn = sqlite3.connect(str(db_path), timeout=5.0)
                cur = conn.cursor()

                # Check table exists
                cur.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='lessons'")
                if cur.fetchone():
                    # Query active/all lessons
                    cur.execute("""
                        SELECT id, situation, failed_action, observed_outcome, lesson,
                               evidence_count, confidence, created_at, expires_at
                        FROM lessons
                        WHERE expires_at IS NULL OR expires_at > ?
                        ORDER BY created_at DESC
                    """, (now,))
                    rows = cur.fetchall()
                    total_lessons = len(rows)

                    if total_lessons > 0:
                        confidences = [r[6] for r in rows if r[6] is not None]
                        avg_conf = (sum(confidences) / len(confidences)) if confidences else 1.0
                        evidence_counts = [r[5] for r in rows if r[5] is not None]
                        max_evidence = max(evidence_counts) if evidence_counts else 0

                        # Unhandled intent detection heuristic
                        for r in rows:
                            action = str(r[2]).lower()
                            outcome = str(r[3]).lower()
                            situation = str(r[1]).lower()
                            conf = float(r[6]) if r[6] is not None else 1.0

                            is_unhandled = (
                                action in {"unhandled_intent", "unknown_intent", "unknown_action", "offline_fail", "no_action"}
                                or "unhandled" in outcome
                                or "unknown action" in outcome
                                or "unhandled" in situation
                                or conf < 0.45
                            )
                            if is_unhandled:
                                db_unhandled += 1

                            lessons_data.append({
                                "id": r[0],
                                "situation": r[1],
                                "failed_action": r[2],
                                "observed_outcome": r[3],
                                "lesson": r[4],
                                "evidence_count": r[5],
                                "confidence": conf,
                            })

                conn.close()
            except Exception as exc:
                logger.warning(f"[ColabBridge] Error reading reflection DB '{db_path}': {exc}")

        # Integrate with in-memory tracking
        effective_streak = max(max_evidence, self._in_memory_failure_streak)
        effective_unhandled = max(db_unhandled, len(self._in_memory_unhandled_intents))
        confidence_deficit = max(0.0, self.config.target_confidence - avg_conf)

        trigger_reasons: List[str] = []
        if effective_streak >= self.config.failure_threshold:
            trigger_reasons.append(
                f"Failure streak ({effective_streak}) reached threshold ({self.config.failure_threshold})"
            )
        if confidence_deficit >= self.config.confidence_deficit_threshold:
            trigger_reasons.append(
                f"Confidence deficit ({confidence_deficit:.2f}) reached threshold ({self.config.confidence_deficit_threshold:.2f}) [avg={avg_conf:.2f}]"
            )
        if effective_unhandled >= self.config.unhandled_intent_threshold:
            trigger_reasons.append(
                f"Unhandled intents ({effective_unhandled}) reached threshold ({self.config.unhandled_intent_threshold})"
            )

        should_trigger = len(trigger_reasons) > 0

        return ReflectionAssessment(
            total_lessons=total_lessons,
            failure_streak=effective_streak,
            unhandled_intents=effective_unhandled,
            average_confidence=round(avg_conf, 3),
            confidence_deficit=round(confidence_deficit, 3),
            should_trigger=should_trigger,
            trigger_reasons=trigger_reasons,
            details={
                "db_lessons": lessons_data,
                "in_memory_streak": self._in_memory_failure_streak,
                "in_memory_unhandled_count": len(self._in_memory_unhandled_intents),
            },
        )

    # ------------------------------------------------------------------
    # In-memory Event Recorders
    # ------------------------------------------------------------------

    def record_failure(
        self,
        situation: str,
        failed_action: str = "general_action",
        observed_outcome: str = "Action verification failed",
        confidence: float = 0.4,
    ) -> None:
        """Increment failure streak and optionally log in reflection DB."""
        with self._lock:
            self._in_memory_failure_streak += 1
        logger.debug(f"[ColabBridge] Failure recorded. In-memory streak: {self._in_memory_failure_streak}")

    def record_success(self) -> None:
        """Reset or decay failure streak on confirmed execution success."""
        with self._lock:
            self._in_memory_failure_streak = max(0, self._in_memory_failure_streak - 1)

    def record_unhandled_intent(self, intent: str, reason: str = "") -> None:
        """Record an unhandled or low-confidence intent event."""
        with self._lock:
            self._in_memory_unhandled_intents.append({
                "intent": intent,
                "reason": reason,
                "timestamp": time.time(),
            })
        logger.debug(f"[ColabBridge] Unhandled intent recorded: '{intent}' ({reason})")

    def reset_streaks(self) -> None:
        """Reset in-memory counters following a bundle trigger."""
        with self._lock:
            self._in_memory_failure_streak = 0
            self._in_memory_unhandled_intents.clear()

    # ------------------------------------------------------------------
    # Dataset Gathering & Lineage Generation
    # ------------------------------------------------------------------

    def collect_training_examples(
        self,
        min_examples: int = 5,
        extra_examples: Optional[List[DatasetExample]] = None,
    ) -> Tuple[List[DatasetExample], List[Dict[str, Any]]]:
        """
        Gathers training examples from:
          1. Explicit extra_examples passed in
          2. ReplayBuffer (if configured and populated)
          3. Synthesized examples derived from reflection lessons & unhandled intents
        """
        collected: Dict[str, DatasetExample] = {}
        lineage_entries: List[Dict[str, Any]] = []

        # 1. Extra examples provided
        if extra_examples:
            for ex in extra_examples:
                collected[ex.example_id] = ex

        # 2. ReplayBuffer partitions
        if self.replay_buffer:
            allowed_partitions = ["gold", "successful", "recovered", "edge_cases", "difficult"]
            for part in allowed_partitions:
                try:
                    for ex in self.replay_buffer.list_partition(part):
                        collected[ex.example_id] = ex
                except Exception as e:
                    logger.debug(f"[ColabBridge] Error reading partition '{part}': {e}")

        # 3. Synthesize from reflection lessons if more examples are needed
        if len(collected) < min_examples:
            lessons = self._fetch_all_lessons()
            for idx, lesson_row in enumerate(lessons):
                eid = hashlib.sha256(f"lesson_{lesson_row['id']}_{idx}".encode()).hexdigest()[:16]
                if eid in collected:
                    continue

                stored_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
                conf = lesson_row.get("confidence", 0.8)
                action_name = str(lesson_row.get("failed_action") or "corrective_step").replace(" ", "_")
                clean_action = "".join(c for c in action_name if c.isalnum() or c == "_") or "corrective_step"
                task_id = f"intent_{lesson_row['id'][:8]}"

                ex = DatasetExample(
                    example_id=eid,
                    trajectory_id=f"traj_reflexion_{lesson_row['id'][:8]}",
                    task_id=task_id,
                    candidate_id="colab-bridge-synthesizer",
                    experiment_id="self-improvement",
                    partition="gold",
                    stored_at=stored_at,
                    quality_score=min(0.95, max(0.75, float(conf))),
                    success=True,
                    action_types=[clean_action],
                    failure_code=None,
                    lineage={
                        "source": "reflexion_memory",
                        "lesson": str(lesson_row.get("lesson") or ""),
                        "situation": str(lesson_row.get("situation") or "")[:120],
                    },
                )
                collected[eid] = ex

        # 4. Synthesize from in-memory unhandled intents if still under quota
        if len(collected) < min_examples:
            with self._lock:
                intents_copy = list(self._in_memory_unhandled_intents)
            for idx, item in enumerate(intents_copy):
                eid = hashlib.sha256(f"unhandled_{idx}_{item['timestamp']}".encode()).hexdigest()[:16]
                if eid in collected:
                    continue
                stored_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
                ex = DatasetExample(
                    example_id=eid,
                    trajectory_id=f"traj_intent_{idx}",
                    task_id=f"intent_{idx}",
                    candidate_id="unhandled-intent-synthesizer",
                    experiment_id="self-improvement",
                    partition="gold",
                    stored_at=stored_at,
                    quality_score=0.90,
                    success=True,
                    action_types=["handle_intent"],
                    failure_code=None,
                    lineage={"intent": item.get("intent", ""), "reason": item.get("reason", "")},
                )
                collected[eid] = ex

        examples_list = list(collected.values())
        for ex in examples_list:
            lineage_entries.append({
                "entry_id": ex.example_id,
                "entry_type": "DATASET_EXAMPLE",
                "source_trajectory_id": ex.trajectory_id,
                "task_id": ex.task_id,
                "candidate_id": ex.candidate_id,
                "quality_score": ex.quality_score,
                "created_at": ex.stored_at,
                "lineage": ex.lineage,
            })

        return examples_list, lineage_entries

    def _fetch_all_lessons(self) -> List[Dict[str, Any]]:
        """Fetch all lesson rows from SQLite reflexion database."""
        db_path = Path(self.config.reflection_db_path)
        if not db_path.exists():
            return []
        try:
            conn = sqlite3.connect(str(db_path), timeout=5.0)
            cur = conn.cursor()
            cur.execute("""
                SELECT id, situation, failed_action, observed_outcome, lesson,
                       evidence_count, confidence, created_at
                FROM lessons
                ORDER BY evidence_count DESC, created_at DESC
            """)
            rows = cur.fetchall()
            conn.close()
            return [
                {
                    "id": r[0],
                    "situation": r[1],
                    "failed_action": r[2],
                    "observed_outcome": r[3],
                    "lesson": r[4],
                    "evidence_count": r[5],
                    "confidence": r[6],
                    "created_at": r[7],
                }
                for r in rows
            ]
        except Exception as exc:
            logger.debug(f"[ColabBridge] Error fetching lessons: {exc}")
            return []

    # ------------------------------------------------------------------
    # Colab Launch Badge & Webhook Dispatch
    # ------------------------------------------------------------------

    def generate_colab_badge(
        self,
        notebook_filename: str,
        repo: Optional[str] = None,
        branch: Optional[str] = None,
        custom_url: Optional[str] = None,
    ) -> Dict[str, str]:
        """
        Generate 1-click Colab launch badge links:
          - Target Colab URL
          - Markdown badge
          - HTML badge
        """
        badge_svg_url = "https://colab.research.google.com/assets/colab-badge.svg"
        if custom_url:
            target_url = custom_url
        else:
            r = repo or self.config.github_repo
            b = branch or self.config.github_branch
            target_url = f"https://colab.research.google.com/github/{r}/blob/{b}/{notebook_filename}"

        markdown = f"[![Open In Colab]({badge_svg_url})]({target_url})"
        html = f'<a href="{target_url}" target="_blank"><img src="{badge_svg_url}" alt="Open In Colab"/></a>'

        return {
            "badge_svg_url": badge_svg_url,
            "target_url": target_url,
            "markdown": markdown,
            "html": html,
        }

    def trigger_webhook(
        self,
        payload: Dict[str, Any],
        webhook_url: Optional[str] = None,
    ) -> Tuple[bool, Optional[int], Optional[str]]:
        """
        Send bundle notification payload to configured webhook.
        Returns (success, status_code, error_message).
        """
        url = webhook_url or self.config.webhook_url
        if not url:
            return False, None, "No webhook URL configured"

        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=data,
            headers={
                "Content-Type": "application/json",
                "User-Agent": "ICE-ColabBridge/1.0",
            },
            method="POST",
        )
        if self.config.webhook_secret:
            req.add_header("Authorization", f"Bearer {self.config.webhook_secret}")

        try:
            with urllib.request.urlopen(req, timeout=5.0) as resp:
                status = resp.status
                return True, status, None
        except Exception as exc:
            code = getattr(exc, "code", None)
            logger.warning(f"[ColabBridge] Webhook notification failed ({code}): {exc}")
            return False, code, str(exc)

    def export_payload(
        self,
        bundle_path: str,
        notebook_path: Optional[str] = None,
        manifest: Optional[BundleManifest] = None,
        dest_dir: Optional[Union[str, Path]] = None,
    ) -> Optional[str]:
        """Optionally copy the bundle ZIP and notebook to an upload directory (e.g. Google Drive sync)."""
        target_dir_str = dest_dir or self.config.upload_dir
        if not target_dir_str:
            return None

        target_dir = Path(target_dir_str)
        target_dir.mkdir(parents=True, exist_ok=True)

        bundle_src = Path(bundle_path)
        bundle_dest = target_dir / bundle_src.name
        shutil.copy2(bundle_src, bundle_dest)

        if notebook_path and Path(notebook_path).exists():
            shutil.copy2(notebook_path, target_dir / Path(notebook_path).name)

        if manifest:
            manifest_dest = target_dir / "latest_manifest.json"
            manifest_dest.write_text(json.dumps(manifest.to_dict(), indent=2), encoding="utf-8")

        return str(bundle_dest)

    # ------------------------------------------------------------------
    # Primary Programmatic Entry Point
    # ------------------------------------------------------------------

    def check_and_trigger_training(
        self,
        min_new_examples: int = 5,
        force: bool = False,
        examples: Optional[List[DatasetExample]] = None,
        bundle_version: Optional[str] = None,
    ) -> ColabTriggerResult:
        """
        Synchronously check reflection failure metrics and trigger bundle generation
        and Colab notebook configuration if conditions are met.
        """
        assessment = self.check_reflection_health()
        should_trigger = force or assessment.should_trigger

        if not should_trigger:
            return ColabTriggerResult(
                triggered=False,
                reason="Reflection failure thresholds not met and force=False",
                assessment=assessment,
                timestamp=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            )

        # Collect training examples
        needed = min_new_examples or self.config.min_new_examples
        collected_examples, lineage_entries = self.collect_training_examples(
            min_examples=needed,
            extra_examples=examples,
        )

        if len(collected_examples) < needed:
            msg = f"Insufficient examples: {len(collected_examples)} < min_new_examples={needed}"
            logger.info(f"[ColabBridge] {msg}")
            return ColabTriggerResult(
                triggered=False,
                reason=msg,
                example_count=len(collected_examples),
                assessment=assessment,
                timestamp=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            )

        # Generate bundle version
        version = bundle_version or f"v{len(self.trigger_history) + 1:04d}"

        # Package bundle via TrainingBundleBuilder
        try:
            zip_path, manifest = self.bundle_builder.build(
                examples=collected_examples,
                lineage_entries=lineage_entries,
                bundle_version=version,
            )
        except Exception as exc:
            err_msg = f"Bundle packaging failed: {exc}"
            logger.error(f"[ColabBridge] {err_msg}")
            return ColabTriggerResult(
                triggered=False,
                reason=err_msg,
                example_count=len(collected_examples),
                assessment=assessment,
                timestamp=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            )

        # Generate Colab Notebook
        notebook_path: Optional[str] = None
        if self.config.auto_generate_notebook:
            try:
                gen = ColabNotebookGenerator(output_dir=str(self.config.notebooks_dir))
                notebook_filename = f"ice_training_{version}.ipynb"
                notebook_path = gen.generate_notebook(
                    bundle_name=Path(zip_path).name,
                    epochs=self.config.epochs,
                    batch_size=self.config.batch_size,
                    learning_rate=self.config.learning_rate,
                    lora_r=self.config.lora_r,
                    lora_alpha=self.config.lora_alpha,
                    seed=self.config.seed,
                    output_filename=notebook_filename,
                )
            except Exception as exc:
                logger.warning(f"[ColabBridge] Colab notebook generation failed: {exc}")

        # Generate 1-Click Launch Badge
        notebook_file = Path(notebook_path).name if notebook_path else self.config.colab_notebook_name
        badge_info = self.generate_colab_badge(notebook_filename=notebook_file)

        # Export / Upload payload if configured
        uploaded_path = self.export_payload(
            bundle_path=zip_path,
            notebook_path=notebook_path,
            manifest=manifest,
        )

        # Dispatch Webhook if configured (or construct payload)
        webhook_payload = {
            "event": "training_bundle_ready",
            "bundle_id": manifest.bundle_id,
            "bundle_version": manifest.bundle_version,
            "bundle_sha256": manifest.bundle_sha256,
            "bundle_path": zip_path,
            "dataset_example_count": manifest.dataset_example_count,
            "colab_badge_url": badge_info["target_url"],
            "colab_badge_markdown": badge_info["markdown"],
            "colab_badge_html": badge_info["html"],
            "notebook_path": notebook_path,
            "timestamp": manifest.created_at,
            "manifest": manifest.to_dict(),
            "assessment": assessment.to_dict(),
        }

        webhook_sent, webhook_code, _ = self.trigger_webhook(webhook_payload)

        # Reset in-memory failure streaks upon successful trigger
        self.reset_streaks()

        trigger_reason = (
            "; ".join(assessment.trigger_reasons)
            if assessment.trigger_reasons
            else "Manual force trigger"
        )

        result = ColabTriggerResult(
            triggered=True,
            reason=trigger_reason,
            bundle_path=zip_path,
            bundle_manifest=manifest.to_dict(),
            notebook_path=notebook_path,
            colab_badge_url=badge_info["target_url"],
            colab_badge_markdown=badge_info["markdown"],
            colab_badge_html=badge_info["html"],
            webhook_sent=webhook_sent,
            webhook_status_code=webhook_code,
            webhook_payload=webhook_payload,
            uploaded_path=uploaded_path,
            example_count=manifest.dataset_example_count,
            timestamp=manifest.created_at,
            assessment=assessment,
        )

        with self._lock:
            self.trigger_history.append(result)
            self.last_trigger_result = result

        logger.success(
            f"[ColabBridge] 🚀 Training bundle generated: {zip_path} "
            f"({manifest.dataset_example_count} examples, sha256={manifest.bundle_sha256[:10]}...)"
        )
        return result

    async def acheck_and_trigger_training(
        self,
        min_new_examples: int = 5,
        force: bool = False,
        examples: Optional[List[DatasetExample]] = None,
        bundle_version: Optional[str] = None,
    ) -> ColabTriggerResult:
        """
        Asynchronous coroutine wrapping check_and_trigger_training.
        Safely executes in threadpool executor so it never blocks the voice or agent event loop.
        """
        return await asyncio.to_thread(
            self.check_and_trigger_training,
            min_new_examples=min_new_examples,
            force=force,
            examples=examples,
            bundle_version=bundle_version,
        )

    # ------------------------------------------------------------------
    # Status Reporting
    # ------------------------------------------------------------------

    def get_status(self) -> Dict[str, Any]:
        """Return comprehensive status of the bridge, triggers, and reflection health."""
        assessment = self.check_reflection_health()
        return {
            "bridge_name": "ColabBridge",
            "reflection_db_path": str(self.config.reflection_db_path),
            "bundles_dir": str(self.config.bundles_dir),
            "notebooks_dir": str(self.config.notebooks_dir),
            "failure_streak": assessment.failure_streak,
            "unhandled_intents": assessment.unhandled_intents,
            "average_confidence": assessment.average_confidence,
            "confidence_deficit": assessment.confidence_deficit,
            "should_trigger": assessment.should_trigger,
            "trigger_reasons": assessment.trigger_reasons,
            "total_triggers": len(self.trigger_history),
            "last_trigger": self.last_trigger_result.to_dict() if self.last_trigger_result else None,
            "min_new_examples": self.config.min_new_examples,
            "target_confidence": self.config.target_confidence,
            "webhook_configured": bool(self.config.webhook_url),
            "upload_configured": bool(self.config.upload_dir),
        }


# ---------------------------------------------------------------------------
# Global Singleton & Programmatic Module-Level API
# ---------------------------------------------------------------------------

_GLOBAL_BRIDGE: Optional[ColabBridge] = None
_GLOBAL_LOCK = threading.Lock()


def get_default_bridge(config: Optional[ColabBridgeConfig] = None) -> ColabBridge:
    """Retrieve or initialize the global ColabBridge singleton."""
    global _GLOBAL_BRIDGE
    with _GLOBAL_LOCK:
        if _GLOBAL_BRIDGE is None:
            _GLOBAL_BRIDGE = ColabBridge(config=config)
        return _GLOBAL_BRIDGE


def reset_default_bridge() -> None:
    """Reset the global singleton (used in test teardown)."""
    global _GLOBAL_BRIDGE
    with _GLOBAL_LOCK:
        _GLOBAL_BRIDGE = None


def check_and_trigger_training(
    min_new_examples: int = 5,
    force: bool = False,
    examples: Optional[List[DatasetExample]] = None,
    config: Optional[ColabBridgeConfig] = None,
    bridge: Optional[ColabBridge] = None,
) -> ColabTriggerResult:
    """
    Clean programmatic API callable by the reflection engine or agent loop.
    Checks failure streaks, confidence deficits, or unhandled intents,
    and packages a training bundle and Colab trigger if needed.
    """
    active_bridge = bridge or get_default_bridge(config)
    return active_bridge.check_and_trigger_training(
        min_new_examples=min_new_examples,
        force=force,
        examples=examples,
    )


async def acheck_and_trigger_training(
    min_new_examples: int = 5,
    force: bool = False,
    examples: Optional[List[DatasetExample]] = None,
    config: Optional[ColabBridgeConfig] = None,
    bridge: Optional[ColabBridge] = None,
) -> ColabTriggerResult:
    """
    Asynchronous version of check_and_trigger_training.
    Can be awaited directly in the agent loop without latency penalty.
    """
    active_bridge = bridge or get_default_bridge(config)
    return await active_bridge.acheck_and_trigger_training(
        min_new_examples=min_new_examples,
        force=force,
        examples=examples,
    )
