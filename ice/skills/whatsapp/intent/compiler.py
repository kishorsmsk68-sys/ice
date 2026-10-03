from typing import Dict, Any
from ice.skills.whatsapp.models import Intent, OperationType

class InvalidIntentError(Exception):
    pass

class IntentCompiler:
    def compile(self, raw_intent: Dict[str, Any]) -> Intent:
        if 'intent_type' not in raw_intent:
            raise InvalidIntentError("Missing required field: intent_type")
        if 'target' not in raw_intent:
            raise InvalidIntentError("Missing required field: target")
            
        try:
            intent_type = OperationType(raw_intent['intent_type'])
        except ValueError:
            raise InvalidIntentError(f"Invalid intent_type: {raw_intent['intent_type']}")
            
        target = raw_intent['target']
        if isinstance(target, str):
            target = {"name": target}
            
        return Intent(
            intent_type=intent_type,
            target=target,
            payload=raw_intent.get('payload', {}),
            source=raw_intent.get('source', 'unknown')
        )
