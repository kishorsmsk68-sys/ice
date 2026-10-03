import uuid
from typing import Dict, Any, Optional

from ice.skills.whatsapp.events.models import EventType, CanonicalEvent

class EventNormalizer:
    """
    Normalizes raw transport events (e.g., Baileys) into CanonicalEvents.
    
    Why: Prevents Baileys-specific event names and structures from bleeding into our system.
    Failure prevented: Tight coupling to the transport layer, which makes it hard to change or upgrade.
    """
    
    EVENT_MAP = {
        "messages.upsert": EventType.MESSAGE_RECEIVED,
        "messages.update": EventType.MESSAGE_STATE_CHANGED,
        "message-receipt.update": EventType.RECEIPT_UPDATED,
        "messages.reaction": EventType.REACTION_UPDATED,
        "contacts.upsert": EventType.CONTACT_UPDATED,
        "contacts.update": EventType.CONTACT_UPDATED,
        "groups.upsert": EventType.GROUP_UPDATED,
        "groups.update": EventType.GROUP_UPDATED,
        "chats.upsert": EventType.CHAT_UPDATED,
        "chats.update": EventType.CHAT_UPDATED,
        "presence.update": EventType.PRESENCE_UPDATED,
        "connection.update": EventType.CONNECTION_STATE_CHANGED,
    }

    def normalize(self, raw_event: Dict[str, Any]) -> CanonicalEvent:
        """
        Normalizes a raw event dictionary into a transport-independent CanonicalEvent.
        """
        event_name = raw_event.get("event") or raw_event.get("type", "")
        event_type = self.EVENT_MAP.get(event_name, EventType.UNKNOWN)
        
        source = raw_event.get("source", "baileys")
        payload = raw_event.get("data", raw_event)
        
        sequence = raw_event.get("sequence")
        if sequence is not None:
            try:
                sequence = int(sequence)
            except (ValueError, TypeError):
                sequence = None
                
        event_id = raw_event.get("event_id")
        if not event_id:
            event_id = str(uuid.uuid4())
            
        return CanonicalEvent(
            event_id=event_id,
            event_type=event_type,
            source=source,
            sequence=sequence,
            payload=payload
        )
