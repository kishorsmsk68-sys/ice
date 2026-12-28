"""
ice/intent.py
─────────────
Intent Classification Engine using BGE-Small and Cosine Similarity.
Provides ultra-fast, local intent routing without full LLM generation overhead.
"""

import threading
import numpy as np
from loguru import logger

# Lazy-loaded inside _load() so importing ice.intent is <10ms instead of ~25s
SentenceTransformer = None
cos_sim = None

class IntentClassifier:
    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5"):
        self.model_name = model_name
        self._model = None
        self._load_lock = threading.Lock()
        self._loading = False
        self._load_started = False
        
        # Define categories and their semantic anchor phrases
        self.anchors = {
            "general_emotion_chat": [
                "how are you feeling today",
                "i am so sad",
                "that is hilarious",
                "hello there",
                "what's up",
                "i feel angry",
                "can we just talk"
            ],
            "information_question": [
                "what is the capital of france",
                "how far is the moon",
                "explain quantum physics",
                "who was the first president",
                "what does dna stand for",
                "what is the weather today",
                "what is the weather in london",
                "will it rain tomorrow",
                "what is the current temperature"
            ],
            "inside_device": [
                "open youtube",
                "click the save button",
                "scroll down the page",
                "minimize the window",
                "launch notepad",
                "type hello world"
            ],
            "web_search": [
                "search the web for python tutorials",
                "google best restaurants near me",
                "look up current weather in new york",
                "find information on the internet about"
            ],
            "reminder": [
                "remind me to call mom at 5pm",
                "set a reminder for tomorrow",
                "add a reminder to buy groceries"
            ],
            "calendar": [
                "what is on my schedule today",
                "add a meeting with john to my calendar",
                "cancel my 3pm appointment",
                "check my calendar"
            ],
            "email": [
                "read my latest emails",
                "send an email to sarah",
                "did i get any new emails",
                "reply to the last email"
            ],
            "messaging": [
                "send a message on whatsapp",
                "text mom i will be late",
                "message my brother",
                "whatsapp john hello",
                "tell sarah i am here on whatsapp"
            ],
            "vision_request": [
                "what is on the screen right now",
                "explain this image to me",
                "what do you see on my screen",
                "read the text on the screen"
            ],
            "navigation": [
                "navigate to the nearest gas station",
                "how long does it take to drive to chicago",
                "give me directions to work",
                "show me a map of paris"
            ],
            "music": [
                "play some relaxing music",
                "pause the song",
                "skip this track",
                "play beatles on spotify"
            ],
            "blender_animation": [
                "create a 3d animation in blender",
                "animate a bouncing ball in blender",
                "make a turntable animation",
                "render a 3d animation video"
            ],
            "game_builder": [
                "make a small game",
                "create a 2d game",
                "build a space shooter game",
                "make a snake game"
            ]
        }
        
        # Will store the pre-computed average embedding vector for each category
        self._category_embeddings = {}

    def start_background_load(self) -> None:
        """Warm up SentenceTransformer + anchor embeddings in a background daemon thread."""
        with self._load_lock:
            if self._model is not None or self._loading or self._load_started:
                return
            self._load_started = True
            self._loading = True

        def _bg():
            try:
                self._load()
            finally:
                with self._load_lock:
                    self._loading = False

        threading.Thread(target=_bg, daemon=True, name="ICE-IntentLoader").start()

    def _load(self):
        global SentenceTransformer, cos_sim
        if SentenceTransformer is None:
            try:
                from sentence_transformers import SentenceTransformer as _ST
                from sentence_transformers.util import cos_sim as _cs
                SentenceTransformer = _ST
                cos_sim = _cs
            except ImportError:
                logger.error("[Intent] sentence-transformers not installed. Intent classification will fallback.")
                return

        logger.info(f"[Intent] Loading embedding model: {self.model_name}")
        try:
            # First attempt local cache only (fast, offline-safe, no network freeze)
            self._model = SentenceTransformer(self.model_name, local_files_only=True)
        except Exception:
            try:
                # Fallback to online fetch if local cache is missing
                self._model = SentenceTransformer(self.model_name)
            except Exception as e:
                logger.warning(f"[Intent] Could not load '{self.model_name}' ({e}). Intent classification will use keyword fallback.")
                self._model = None
                return
        
        logger.info("[Intent] Pre-computing semantic anchors...")
        try:
            for category, phrases in self.anchors.items():
                # For BGE models, query text often needs a specific prefix, but for pure similarity, standard encoding works.
                embeddings = self._model.encode(phrases, convert_to_tensor=True)
                # Average the embeddings to create a single 'centroid' for the category
                centroid = embeddings.mean(dim=0)
                # Normalize it
                centroid = centroid / centroid.norm(p=2)
                self._category_embeddings[category] = centroid
                
            logger.success("[Intent] Intent Engine ready.")
        except Exception as e:
            logger.warning(f"[Intent] Failed pre-computing semantic anchors: {e}")
            self._model = None

    @staticmethod
    def _keyword_classify(text: str) -> tuple[str, float]:
        """Instant (<1ms) deterministic fallback while BGE is warming up."""
        t = text.lower().strip()
        if any(w in t for w in ("whatsapp", "whats app", "text ", "message ")):
            return "messaging", 0.85
        if any(w in t for w in ("gmail", "email", "mail", "inbox")):
            return "email", 0.85
        if any(w in t for w in ("calendar", "schedule", "meeting", "event", "agenda")):
            return "calendar", 0.85
        if any(w in t for w in ("remind", "reminder")):
            return "reminder", 0.85
        if any(w in t for w in ("animate", "animation", "keyframe", "turntable", "blender")):
            return "blender_animation", 0.90
        if any(w in t for w in ("game", "snake", "pong", "breakout", "platformer", "shooter")):
            return "game_builder", 0.90
        if any(w in t for w in ("search ", "google ", "look up ")):
            return "web_search", 0.80
        if any(w in t for w in ("what is on the screen", "what do you see", "read the text on the screen")):
            return "vision_request", 0.85
        if any(w in t for w in ("hi", "hello", "hey", "how are you", "thanks", "thank you")):
            return "general_emotion_chat", 0.80
        if t.startswith(("what ", "who ", "why ", "how ", "when ", "where ")) and not any(
            w in t for w in ("open", "launch", "click", "type", "calendar", "email", "screen")
        ):
            return "information_question", 0.75
        return "inside_device", 0.75

    def classify(self, text: str) -> tuple[str, float]:
        """
        Classify the text into one of the known categories.
        Returns (category_name, confidence_score)
        """
        if self._model is None:
            # Never block interactive startup/first-command on BGE; warm in background
            self.start_background_load()
            return self._keyword_classify(text)

        # Encode the incoming query
        # BGE models recommend using 'Represent this sentence for searching relevant passages: ' for asymmetric retrieval,
        # but for symmetric semantic similarity, direct encoding is usually fine.
        query_embedding = self._model.encode([text], convert_to_tensor=True)
        query_embedding = query_embedding / query_embedding.norm(p=2)

        best_category = "unknown"
        best_score = -1.0

        for category, centroid in self._category_embeddings.items():
            # Cosine similarity between normalized vectors is dot product
            score = (query_embedding * centroid).sum().item()
            if score > best_score:
                best_score = score
                best_category = category

        logger.debug(f"[Intent] Classified '{text}' as {best_category} (Score: {best_score:.3f})")
        return best_category, best_score
