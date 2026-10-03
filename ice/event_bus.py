"""
ice/event_bus.py
────────────────
Centralized Publish/Subscribe event bus for Ice AI.
Allows disconnected components (like the background Monitor thread and the
main Agent loop) to communicate via typed events.
"""

from __future__ import annotations

import queue
from dataclasses import dataclass
from enum import Enum, auto
from typing import Any, Callable, Dict, List

from loguru import logger


class EventType(Enum):
    # Lifecycle
    STEP_START = auto()
    STEP_SUCCESS = auto()
    STEP_FAILED = auto()
    
    # Anomaly / Interruptions
    ANOMALY_DETECTED = auto()
    
    # System
    ABORT = auto()


@dataclass
class Event:
    type: EventType
    payload: Any = None


class EventBus:
    """A singleton thread-safe event bus."""
    _instance = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(EventBus, cls).__new__(cls)
            cls._instance._subscribers = {}
            cls._instance._queue = queue.Queue()
        return cls._instance

    def subscribe(self, event_type: EventType, callback: Callable[[Event], None]) -> None:
        if event_type not in self._subscribers:
            self._subscribers[event_type] = []
        self._subscribers[event_type].append(callback)

    def publish(self, event_type: EventType, payload: Any = None) -> None:
        event = Event(type=event_type, payload=payload)
        logger.debug(f"[EventBus] Emitting {event_type.name}")
        
        # Immediate dispatch (synchronous callbacks)
        # Note: Callbacks run in the thread of the publisher.
        if event_type in self._subscribers:
            for callback in self._subscribers[event_type]:
                try:
                    callback(event)
                except Exception as e:
                    logger.error(f"[EventBus] Error in callback for {event_type.name}: {e}")

# Global instance
bus = EventBus()
