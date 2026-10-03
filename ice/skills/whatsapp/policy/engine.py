from typing import Optional
from ice.skills.whatsapp.models import Intent, OperationType, ContactCandidate, CapabilityContract, PolicyDecision

class PolicyEngine:
    def __init__(self):
        self.requests_this_minute = 0
        
    def evaluate(self, intent: Intent, candidate: Optional[ContactCandidate], capability: CapabilityContract, confidence: str = "HIGH") -> PolicyDecision:
        if self.requests_this_minute >= 10:
            return PolicyDecision.DENY
            
        if not candidate:
            return PolicyDecision.DENY
            
        if getattr(candidate, 'is_blocked', False):
            return PolicyDecision.DENY
            
        if getattr(candidate, 'is_group', False) and confidence == "LOW":
            return PolicyDecision.REQUIRE_CONFIRMATION
            
        return PolicyDecision.ALLOW

