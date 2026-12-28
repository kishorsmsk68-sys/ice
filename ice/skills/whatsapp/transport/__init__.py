"""
WhatsApp Transport implementations.
"""

from ice.skills.whatsapp.transport.base import (
    WhatsAppTransport,
    TransportResult,
    WhatsAppTransportError,
    TransportOfflineError,
    TransportAuthError,
    TransportTimeoutError,
    TransportProtocolError,
)
from ice.skills.whatsapp.transport.browser import BrowserTransport
from ice.skills.whatsapp.transport.desktop import DesktopTransport
from ice.skills.whatsapp.transport.baileys_proxy import BaileysTransport
from ice.skills.whatsapp.transport.composite import CompositeWhatsAppTransport

__all__ = [
    "WhatsAppTransport",
    "TransportResult",
    "WhatsAppTransportError",
    "TransportOfflineError",
    "TransportAuthError",
    "TransportTimeoutError",
    "TransportProtocolError",
    "BrowserTransport",
    "DesktopTransport",
    "BaileysTransport",
    "CompositeWhatsAppTransport",
]
