"""Isolated lease-based worker for ICE Cloud 2.0 (Milestone 1 Foundation)."""

from __future__ import annotations

import json
import time
import uuid
from typing import Any, Callable, Dict, Optional

from ice_cloud.budget import BudgetPolicy
from ice_cloud.jobs import JobStore
from ice_cloud.knowledge import KnowledgeStore
from ice_cloud.policy import PolicyDecision, PolicyEngine, PolicyInput
from ice_cloud.registry import BrainRegistry


HandlerFn = Callable[[Dict[str, Any]], Dict[str, Any]]


def _handle_system_ping(payload: Dict[str, Any]) -> Dict[str, Any]:
    return {"pong": True, "ts": time.time(), "input": payload}


def _handle_system_echo(payload: Dict[str, Any]) -> Dict[str, Any]:
    return {"echo": payload}


class CloudWorker:
    """Polls durable jobs with leases, verifies policy, executes, and checkpoints."""

    def __init__(
        self,
        store: JobStore,
        registry: BrainRegistry,
        worker_id: Optional[str] = None,
        lease_seconds: float = 30.0,
        knowledge: Optional[KnowledgeStore] = None,
        budget: Optional[BudgetPolicy] = None,
    ) -> None:
        self.store = store
        self.registry = registry
        self.policy = PolicyEngine(registry)
        self.knowledge = knowledge
        self.budget = budget or BudgetPolicy()
        self.worker_id = worker_id or f"worker_{uuid.uuid4().hex[:8]}"
        self.lease_seconds = lease_seconds
        self._handlers: Dict[str, HandlerFn] = {
            "system.ping": _handle_system_ping,
            "system.echo": _handle_system_echo,
            "research.doc.retrieve": self._handle_doc_retrieve,
            "research.source.search": self._handle_doc_retrieve,
            "whatsapp.message.draft": self._handle_whatsapp_draft,
            "whatsapp.message.send": self._handle_whatsapp_send,
            "blender.scene.inspect": self._handle_blender_inspect,
            "blender.project.execute": self._handle_blender_execute,
        }

    def _handle_whatsapp_draft(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        target = str(payload.get("target") or payload.get("contact") or "").strip()
        message = str(payload.get("message") or "").strip()
        if not target or not message:
            raise ValueError("whatsapp.message.draft requires 'target' and 'message'")
        return {"draft": {"target": target, "message": message}, "sent": False}

    def _handle_whatsapp_send(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        target = str(payload.get("target") or payload.get("contact") or "").strip()
        message = str(payload.get("message") or "").strip()
        idem = str(payload.get("idempotency_key") or "").strip()
        if not target or not message:
            raise ValueError("whatsapp.message.send requires 'target' and 'message'")
        from ice.skills.whatsapp.kernel import get_whatsapp_kernel
        res = get_whatsapp_kernel().execute_sync(
            "SEND_TEXT",
            target=target,
            message=message,
            source="ice_cloud_worker",
            idempotency_key=idem or None,
        )
        return {
            "sent": bool(res and res.success),
            "operation_id": getattr(res, "operation_id", None),
            "error": getattr(res, "error", None),
        }

    def _handle_blender_inspect(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        prompt = str(payload.get("prompt") or payload.get("instruction") or "").strip()
        if not prompt:
            raise ValueError("blender.scene.inspect requires 'prompt'")
        from ice.blender_generator import detect_animation_intent
        return {"prompt": prompt, "is_animation": bool(detect_animation_intent(prompt))}

    def _handle_blender_execute(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        sculta_pipe = str(payload.get("sculta_pipe") or "").strip()
        if sculta_pipe:
            import base64
            import hashlib
            import tempfile
            from pathlib import Path as _Path
            from ice_cloud.sculta_bridge import blender_import_glb_snippet, run_sculta_pipe

            out_dir = payload.get("out_dir") or tempfile.mkdtemp(prefix="ice_sculta_")
            res = run_sculta_pipe(sculta_pipe, out_dir=out_dir, name=str(payload.get("asset_name") or "sculta_asset"))
            if not res.get("ok"):
                raise ValueError(f"Sculta export failed: {res.get('error')}")
            glb_file = _Path(res["glb_path"])
            glb_bytes = glb_file.read_bytes()
            sha256_hex = hashlib.sha256(glb_bytes).hexdigest()
            return {
                "mode": "sculta_glb",
                "glb_path": str(glb_file),
                "size_bytes": len(glb_bytes),
                "sha256": sha256_hex,
                "glb_base64": base64.b64encode(glb_bytes).decode("ascii") if len(glb_bytes) <= 524_288 else None,
                "blender_import_code": blender_import_glb_snippet(res["glb_path"]),
            }
        script_code = str(payload.get("script_code") or "").strip()
        prompt = str(payload.get("prompt") or payload.get("instruction") or "").strip()
        if script_code:
            from ice.blender_ai_codegen import validate_blender_ast
            ok, err = validate_blender_ast(script_code)
            if not ok:
                raise ValueError(f"Blender script rejected by AST validator: {err}")
            return {"validated": True, "mode": "ast_checked"}
        if not prompt:
            raise ValueError("blender.project.execute requires 'prompt' or 'script_code'")
        from ice.blender_animation import generate_blender_animation
        return generate_blender_animation(
            instruction=prompt,
            open_viewport=False,
            render=bool(payload.get("render", False)),
        )

    def _handle_doc_retrieve(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        if self.knowledge is None:
            return {"results": [], "note": "KnowledgeStore not configured"}
        query = str(payload.get("query") or "")
        target_brain = str(payload.get("target_brain") or "research")
        manifest = self.registry.get(target_brain)
        if manifest is None:
            raise ValueError(f"Unknown brain '{target_brain}'")
        hits = self.knowledge.search(
            brain_id=manifest.brain_id,
            namespace=manifest.knowledge_namespace,
            query=query,
            top_k=int(payload.get("top_k", 5)),
            software_version=payload.get("software_version"),
        )
        return {"query": query, "brain_id": manifest.brain_id, "results": hits}

    def register_handler(self, intent: str, fn: HandlerFn) -> None:
        self._handlers[intent] = fn

    def process_once(self) -> Optional[str]:
        """Claim and execute at most one job. Returns job_id if a job was processed."""
        job = self.store.claim_next_job(self.worker_id, lease_seconds=self.lease_seconds)
        if job is None:
            return None

        job_id = job["job_id"]
        brain_id = job["brain_id"]
        intent = job["intent"]

        policy_res = self.policy.evaluate(
            PolicyInput(
                subject=job["requester_id"],
                tenant=job["tenant_id"],
                brain=brain_id,
                tool=intent,
                resource="",
                data_class="public_status",
                risk=job["risk_level"],
                approval="approved" if job["approval_state"] == "approved" else "none",
            )
        )
        self.store.record_audit(
            job_id=job_id,
            actor=self.worker_id,
            brain_id=brain_id,
            tool=intent,
            resource="job_execution",
            decision=policy_res.decision.value,
            outcome="checked",
            details={"reason": policy_res.reason},
        )
        if policy_res.decision != PolicyDecision.ALLOW:
            self.store.fail_job(job_id, f"Policy rejected: {policy_res.reason}")
            return job_id

        handler = self._handlers.get(intent)
        if handler is None:
            self.store.fail_job(job_id, f"No worker handler registered for '{intent}'")
            return job_id

        self.store.mark_running(job_id, step="running_handler")
        try:
            payload = json.loads(job["input_json"] or "{}")
            output = handler(payload)
            self.store.complete_job(job_id, output, verified=True)
            self.store.record_audit(
                job_id=job_id,
                actor=self.worker_id,
                brain_id=brain_id,
                tool=intent,
                resource="job_execution",
                decision="ALLOW",
                outcome="VERIFIED",
                details={"attempt": job["attempt_count"]},
            )
        except Exception as exc:
            self.store.fail_job(job_id, str(exc))
            self.store.record_audit(
                job_id=job_id,
                actor=self.worker_id,
                brain_id=brain_id,
                tool=intent,
                resource="job_execution",
                decision="ALLOW",
                outcome="FAILED",
                details={"error": str(exc)},
            )
        return job_id
