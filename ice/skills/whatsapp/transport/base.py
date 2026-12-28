"""
Abstract base class for WhatsApp transport implementations.

The LLM decides WHAT. Deterministic software decides HOW. Never let AI directly call transport.
All WhatsApp write operations must go through the Transactional Outbox.
"""
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Dict, Any, List, Optional


class TransportResult(str):
    """
    Result of a transport operation, inheriting from str for 100% backward compatibility
    with code expecting a message_id string, while providing structured result attributes.
    """
    def __new__(
        cls,
        message_id: str,
        success: bool = True,
        transport_name: str = "",
        error: Optional[str] = None,
    ):
        instance = super().__new__(cls, message_id)
        instance.success = success
        instance.message_id = message_id
        instance.transport_name = transport_name
        instance.error = error
        return instance


@dataclass
class TransportEvent:
    raw_type: str
    raw_data: Dict[str, Any]
    timestamp: float


class WhatsAppTransportError(Exception):
    """Base exception for transport errors."""
    pass

class TransportOfflineError(WhatsAppTransportError):
    pass

class TransportAuthError(WhatsAppTransportError):
    pass

class TransportTimeoutError(WhatsAppTransportError):
    pass

class TransportProtocolError(WhatsAppTransportError):
    pass


class WhatsAppTransport(ABC):
    """
    Abstract base class for WhatsApp transport implementations.
    """
    
    @abstractmethod
    async def connect(self) -> None:
        pass
        
    @abstractmethod
    async def disconnect(self) -> None:
        pass
        
    @abstractmethod
    async def send_text(self, jid: str, text: str) -> str:
        """Returns message_id."""
        pass
        
    @abstractmethod
    async def send_media(self, jid: str, media_path: str, caption: Optional[str] = None) -> str:
        """Returns message_id."""
        pass
        
    @abstractmethod
    async def react(self, message_id: str, reaction: str) -> bool:
        pass
        
    @abstractmethod
    async def get_contact(self, jid: str) -> Dict[str, Any]:
        pass
        
    @abstractmethod
    async def get_chat(self, chat_id: str) -> Dict[str, Any]:
        pass
        
    @abstractmethod
    async def get_message(self, message_id: str) -> Dict[str, Any]:
        pass
        
    @abstractmethod
    async def search_messages(self, query: str, filters: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        pass
        
    @abstractmethod
    async def capabilities(self) -> Dict[str, Any]:
        pass
        
    @abstractmethod
    async def health(self) -> str:
        pass

    def is_available(self) -> bool:
        """Returns True if the transport is connected and available."""
        if hasattr(self, "is_connected"):
            try:
                return bool(self.is_connected())
            except Exception:
                return False
        return True
