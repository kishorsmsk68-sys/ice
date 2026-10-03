"""
Abstract base class for WhatsApp transport implementations.

The LLM decides WHAT. Deterministic software decides HOW. Never let AI directly call transport.
All WhatsApp write operations must go through the Transactional Outbox.
"""
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Dict, Any, List, Optional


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
