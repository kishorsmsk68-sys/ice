"""
ice/intent.py
─────────────
Intent Classification Engine using BGE-Small and Cosine Similarity.
Provides ultra-fast, local intent routing without full LLM generation overhead.
"""

import numpy as np
from loguru import logger

try:
    from sentence_transformers import SentenceTransformer
    from sentence_transformers.util import cos_sim
except ImportError:
    SentenceTransformer = None

class IntentClassifier:
    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5"):
        self.model_name = model_name
        self._model = None
        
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
            ]
        }
        
        # Will store the pre-computed average embedding vector for each category
        self._category_embeddings = {}

    def _load(self):
        if not SentenceTransformer:
            logger.error("[Intent] sentence-transformers not installed. Intent classification will fallback.")
            return

        logger.info(f"[Intent] Loading embedding model: {self.model_name}")
        self._model = SentenceTransformer(self.model_name)
        
        logger.info("[Intent] Pre-computing semantic anchors...")
        for category, phrases in self.anchors.items():
            # For BGE models, query text often needs a specific prefix, but for pure similarity, standard encoding works.
            embeddings = self._model.encode(phrases, convert_to_tensor=True)
            # Average the embeddings to create a single 'centroid' for the category
            centroid = embeddings.mean(dim=0)
            # Normalize it
            centroid = centroid / centroid.norm(p=2)
            self._category_embeddings[category] = centroid
            
        logger.success("[Intent] Intent Engine ready.")

    def classify(self, text: str) -> tuple[str, float]:
        """
        Classify the text into one of the known categories.
        Returns (category_name, confidence_score)
        """
        if self._model is None:
            self._load()
            
        if self._model is None:
            # Fallback if dependencies are missing
            return "inside_device", 1.0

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
