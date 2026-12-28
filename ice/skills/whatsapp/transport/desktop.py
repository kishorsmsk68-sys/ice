import uuid
from typing import Dict, Any, List, Optional
from ice.skills.whatsapp.transport.base import (
    WhatsAppTransport, 
    TransportResult,
    TransportOfflineError,
)

class DesktopTransport(WhatsAppTransport):
    async def connect(self) -> None:
        try:
            import pyautogui
        except ImportError:
            raise TransportOfflineError("pyautogui is not available")
            
    async def disconnect(self) -> None:
        pass

    def is_available(self) -> bool:
        try:
            import pyautogui
            return True
        except ImportError:
            return False
        
    async def send_text(self, jid: str, text: str) -> TransportResult:
        try:
            from ice.whatsapp_desktop import send_message_safe
        except ImportError:
            raise TransportOfflineError("ice.whatsapp_desktop is not available")
            
        contact_name = jid.split('@')[0] if '@' in jid else jid
        
        success = send_message_safe(contact_name, text)
        if not success:
            raise TransportOfflineError(f"Failed to send message to {contact_name}")
            
        msg_id = str(uuid.uuid4())
        return TransportResult(msg_id, success=True, transport_name="desktop")
        
    async def send_media(self, jid: str, media_path: str, caption: Optional[str] = None) -> TransportResult:
        try:
            from ice.whatsapp_desktop import send_media_safe
        except ImportError:
            raise TransportOfflineError("ice.whatsapp_desktop is not available")
            
        contact_name = jid.split('@')[0] if '@' in jid else jid
        
        success = send_media_safe(contact_name, media_path, caption or "")
        if not success:
            raise TransportOfflineError(f"Failed to send media to {contact_name}")
            
        msg_id = str(uuid.uuid4())
        return TransportResult(msg_id, success=True, transport_name="desktop")
        
    async def send_voice_note(self, jid: str, audio_path: str = "", duration_s: float = 5.0) -> TransportResult:
        try:
            from ice.whatsapp_desktop import send_voice_note_safe
        except ImportError:
            raise TransportOfflineError("ice.whatsapp_desktop is not available")
            
        contact_name = jid.split('@')[0] if '@' in jid else jid
        success = send_voice_note_safe(contact_name, audio_path, duration_s)
        if not success:
            raise TransportOfflineError(f"Failed to send voice note to {contact_name}")
        msg_id = str(uuid.uuid4())
        return TransportResult(msg_id, success=True, transport_name="desktop")

    async def open_chat(self, jid: str) -> str:
        try:
            from ice.whatsapp_desktop import open_chat_safe
        except ImportError:
            raise TransportOfflineError("ice.whatsapp_desktop is not available")
            
        contact_name = jid.split('@')[0] if '@' in jid else jid
        success = open_chat_safe(contact_name)
        if not success:
            raise TransportOfflineError(f"Failed to open chat for {contact_name}")
        return str(uuid.uuid4())

    async def react(self, message_id: str, reaction: str) -> bool:
        raise NotImplementedError("Desktop automation cannot react yet")
        
    async def get_contact(self, jid: str) -> Dict[str, Any]:
        return {"jid": jid, "name": jid.split('@')[0] if '@' in jid else jid}
        
    async def get_chat(self, chat_id: str) -> Dict[str, Any]:
        return {"chat_id": chat_id}
        
    async def get_message(self, message_id: str) -> Dict[str, Any]:
        return {"message_id": message_id}
        
    async def search_messages(self, query: str, filters: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        try:
            from ice.whatsapp_desktop import search_messages_safe
            success = search_messages_safe(query)
            return [{"query": query, "status": "searched" if success else "failed"}]
        except Exception:
            return []
        
    async def capabilities(self) -> Dict[str, Any]:
        return {
            "send_text": True,
            "send_media": True,
            "send_voice_note": True,
            "open_chat": True,
            "search_messages": True
        }
        
    async def health(self) -> str:
        try:
            import pyautogui
            return "ok"
        except ImportError:
            return "offline"
