"""
ice/knowledge_graph.py
──────────────────────
UI Knowledge Graph (Phase 11).

Maintains a graph-based understanding of the UI hierarchies across the OS.
Instead of treating UI elements as independent text chunks (ChromaDB), this
allows the agent to understand structural relationships (e.g., "The Compose
button is inside the left sidebar, which is inside Gmail, which is in Chrome").
"""

from __future__ import annotations

from typing import Optional

from loguru import logger

try:
    import networkx as nx
except ImportError:
    nx = None
    logger.warning("[UIKnowledgeGraph] networkx not installed. Graph will be disabled.")


class UIKnowledgeGraph:
    """NetworkX-based graph of UI element relationships."""

    def __init__(self):
        self.graph = nx.DiGraph() if nx else None
        self._enabled = nx is not None

    def add_relationship(self, parent: str, child: str, rel_type: str = "contains") -> None:
        """
        Add a relationship between two UI elements.
        e.g., add_relationship("chrome", "gmail tab", "contains")
        """
        if not self._enabled:
            return
            
        parent = parent.lower().strip()
        child = child.lower().strip()
        
        if not parent or not child:
            return
            
        self.graph.add_node(parent, type="container")
        self.graph.add_node(child, type="element")
        self.graph.add_edge(parent, child, relation=rel_type)
        
        # Keep graph size bounded in memory
        if self.graph.number_of_nodes() > 5000:
            logger.debug("[UIKnowledgeGraph] Pruning old nodes to save memory.")
            nodes_to_remove = list(self.graph.nodes())[:1000]
            self.graph.remove_nodes_from(nodes_to_remove)

    def get_context(self, element: str) -> str:
        """
        Return the parent chain for an element.
        Returns: "chrome > gmail > compose button"
        """
        if not self._enabled:
            return element
            
        el = element.lower().strip()
        if el not in self.graph:
            return element

        try:
            # Find all ancestors
            ancestors = nx.ancestors(self.graph, el)
            if not ancestors:
                return element
                
            # Naive path formatting (assuming tree-like structure)
            # In a real DAG, we'd want the shortest path from a known root (like the app)
            path = list(ancestors)[:3]  # Limit to 3 levels deep
            return " > ".join(reversed(path)) + f" > {element}"
        except Exception as e:
            logger.debug(f"[UIKnowledgeGraph] Context extraction failed: {e}")
            return element

    def find_elements(self, app: str, description: str) -> list[str]:
        """
        Find elements matching a description inside an app's subgraph.
        Useful for resolving "click the settings icon" when multiple exist globally,
        but only one is in the active app.
        """
        if not self._enabled:
            return []
            
        app = app.lower().strip()
        desc = description.lower().strip()
        
        if app not in self.graph:
            return []
            
        try:
            # Extract subgraph (elements reachable from app)
            subgraph = nx.ego_graph(self.graph, app, radius=5)
            # Find nodes matching description
            return [n for n in subgraph if desc in n]
        except Exception:
            return []
