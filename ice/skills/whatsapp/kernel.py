import asyncio
import os
import uuid
from pathlib import Path
from dataclasses import dataclass
from typing import Optional
from loguru import logger

@dataclass
class OperationResult:
    success: bool
    operation_id: str = ''
    message: str = ''
    error: str = ''

class WhatsAppKernel:
    """Central orchestrator for the ICE WhatsApp Skill V10."""
    
    _instance = None  # singleton
    
    def __init__(self, db_path: Optional[str] = None):
        # Default DB path
        if db_path is None:
            db_path = str(Path.home() / '.ice' / 'whatsapp_twin.db')
            os.makedirs(os.path.dirname(db_path), exist_ok=True)
        
        # Initialize Database
        from ice.skills.whatsapp.state.database import Database
        self._db = Database(db_path)
        self._db.initialize()
        
        # Initialize Repositories
        from ice.skills.whatsapp.state.repositories import ContactRepo, CapabilityRepo
        self._contact_repo = ContactRepo(self._db)
        self._capability_repo = CapabilityRepo(self._db)
        
        # Initialize V10 Pipeline Components
        from ice.skills.whatsapp.intent.compiler import IntentCompiler
        from ice.skills.whatsapp.policy.engine import PolicyEngine
        from ice.skills.whatsapp.contacts.resolver import ContactResolver
        from ice.skills.whatsapp.capabilities.registry import CapabilityRegistry
        from ice.skills.whatsapp.outbox.store import OutboxStore
        from ice.skills.whatsapp.verification.engine import VerificationEngine
        
        self._intent_compiler = IntentCompiler()
        self._policy_engine = PolicyEngine()
        self._contact_resolver = ContactResolver(self._contact_repo)
        self._capability_registry = CapabilityRegistry(self._capability_repo)
        
        self._outbox_store = OutboxStore(self._db)
        self._verification = VerificationEngine(self._outbox_store)
        
        # Transport: Desktop (pyautogui) for now
        from ice.skills.whatsapp.transport.desktop import DesktopTransport
        self._transport = DesktopTransport()
        
        logger.info('[WhatsApp Kernel] V10 initialized with DesktopTransport')
    
    def execute_sync(self, intent_type: str, target: str, message: str = '',
                     media_path: str = '', caption: str = '', duration_s: float = 5.0,
                     source: str = 'agent') -> OperationResult:
        """Synchronous entry point for the ICE agent."""
        from ice.skills.whatsapp.models import (
            OperationState, PolicyDecision, Operation, OutboxRecord, generate_idempotency_key
        )
        
        # 1. Build structured intent dict
        raw_intent = {
            'intent_type': intent_type,
            'target': target,
            'payload': {'text': message, 'media_path': media_path, 'caption': caption, 'duration_s': duration_s},
            'source': source
        }
        
        try:
            intent = self._intent_compiler.compile(raw_intent)
        except Exception as e:
            return OperationResult(success=False, error=f"Intent compilation failed: {e}")
            
        # 2. Resolve contact
        try:
            candidates, confidence = self._contact_resolver.resolve(target)
            if not candidates:
                return OperationResult(success=False, error=f"Could not resolve contact: {target}")
            candidate = candidates[0]
        except Exception as e:
            return OperationResult(success=False, error=f"Contact resolution failed: {e}")
            
        # 3. Check capability
        try:
            self._capability_registry.check(intent.intent_type.value)
            capability = self._capability_registry.get(intent.intent_type.value)
        except Exception as e:
            return OperationResult(success=False, error=f"Capability error: {e}")
            
        # 4. Evaluate policy
        policy_decision = self._policy_engine.evaluate(intent, candidate, capability, confidence.value)
        if policy_decision == PolicyDecision.DENY:
            return OperationResult(success=False, error="Policy denied operation")
        elif policy_decision == PolicyDecision.REQUIRE_CONFIRMATION:
            return OperationResult(success=False, error="Policy requires confirmation")
            
        # Record in outbox
        operation_id = str(uuid.uuid4())
        jid_or_name = candidate.jid if candidate.jid else candidate.display_name
        
        idempotency_key = generate_idempotency_key(
            operation_id=operation_id,
            normalized_recipient=candidate.normalized_name,
            normalized_payload=message or media_path or intent_type
        )
        
        op = Operation(
            operation_id=operation_id,
            type=intent.intent_type,
            target=jid_or_name,
            state=OperationState.READY,
            idempotency_key=idempotency_key,
            payload_hash=message or media_path
        )
        
        outbox_rec = OutboxRecord(
            operation_id=operation_id,
            idempotency_key=idempotency_key,
            recipient_jid=jid_or_name,
            payload_hash=message or media_path,
            state=OperationState.READY
        )
        
        self._outbox_store.submit(op, outbox_rec)
        
        # 5. Dispatch
        self._outbox_store.update_operation_state(operation_id, OperationState.DISPATCHING)
        try:
            loop = None
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                pass
                
            def _dispatch_async():
                op_val = intent.intent_type.value
                if op_val == "SEND_MEDIA":
                    return self._transport.send_media(jid_or_name, media_path, caption)
                elif op_val == "SEND_VOICE_NOTE":
                    return self._transport.send_voice_note(jid_or_name, media_path, duration_s)
                elif op_val == "OPEN_CHAT":
                    return self._transport.open_chat(jid_or_name)
                elif op_val == "SEARCH_MESSAGES":
                    return self._transport.search_messages(message or target)
                else:
                    return self._transport.send_text(jid_or_name, message)

            if loop and loop.is_running():
                import threading
                result_container = []
                exc_container = []
                def run():
                    try:
                        result_container.append(asyncio.run(_dispatch_async()))
                    except Exception as e:
                        exc_container.append(e)
                t = threading.Thread(target=run)
                t.start()
                t.join()
                if exc_container:
                    raise exc_container[0]
                message_id = result_container[0]
            else:
                message_id = asyncio.run(_dispatch_async())
                
            self._outbox_store.update_operation_state(
                operation_id, OperationState.MESSAGE_ID_OBTAINED, transport_message_id=str(message_id)
            )
            return OperationResult(success=True, operation_id=operation_id, message="Dispatched successfully")
            
        except Exception as e:
            self._outbox_store.update_operation_state(
                operation_id, OperationState.FAILED_RETRYABLE, last_error=str(e)
            )
            return OperationResult(success=False, operation_id=operation_id, error=f"Transport failed: {e}")

def get_whatsapp_kernel() -> WhatsAppKernel:
    if WhatsAppKernel._instance is None:
        WhatsAppKernel._instance = WhatsAppKernel()
    return WhatsAppKernel._instance
