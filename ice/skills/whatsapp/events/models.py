import uuid
import time
from enum import Enum
from dataclasses import dataclass, field
from typing import Optional, Dict, Any

class EventType(Enum):
    MESSAGE_RECEIVED = "MESSAGE_RECEIVED"
    MESSAGE_STATE_CHANGED = "MESSAGE_STATE_CHANGED"
    MESSAGE_DELETED = "MESSAGE_DELETED"
    RECEIPT_UPDATED = "RECEIPT_UPDATED"
    REACTION_UPDATED = "REACTION_UPDATED"
    CONTACT_UPDATED = "CONTACT_UPDATED"
    CHAT_UPDATED = "CHAT_UPDATED"
    GROUP_UPDATED = "GROUP_UPDATED"
    PRESENCE_UPDATED = "PRESENCE_UPDATED"
    CONNECTION_STATE_CHANGED = "CONNECTION_STATE_CHANGED"
    CAPABILITY_CHANGED = "CAPABILITY_CHANGED"
    UNKNOWN = "UNKNOWN"

@dataclass
class CanonicalEvent:
    """
    Canonical Event representing a transport-independent event.
    
    Why: Baileys events must never propagate directly. We normalize them to prevent 
    transport-specific details from leaking into the core business logic.
    """
    event_type: EventType
    source: str
    payload: Dict[str, Any]
    
    # PRIMARY EVENT IDENTITY for deduplication. Never trust sequence for identity.
    event_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    
    # ORDERING/REPLAY INFO only. NULL if source provides no trustworthy sequence.
    sequence: Optional[int] = None
    
    processed: bool = False
    created_at: float = field(default_factory=time.time)
