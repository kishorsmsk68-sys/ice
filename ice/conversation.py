"""
ice/conversation.py
───────────────────
Stateful Conversation Manager using LangGraph.
Routes categorized intents to their appropriate handlers (Task vs Chat).
"""

from typing import TypedDict, Optional, Any
from loguru import logger
from ice.intent import IntentClassifier

# Define the state for the conversation graph
class AgentState(TypedDict):
    input_text: str
    emotion: str
    intent: str
    intent_score: float
    chat_response: Optional[str]
    task_action: Optional[str]
    world_context: Optional[str]

class ConversationManager:
    def __init__(self, lazy: bool = True):
        from collections import deque
        self.intent_classifier = IntentClassifier()
        self.graph = None
        if lazy:
            self.intent_classifier.start_background_load()
        else:
            self.intent_classifier._load()
            self.graph = self._build_graph()
        self.history = deque(maxlen=6)  # Store last 6 messages (3 turns)

    def _build_graph(self):
        from langgraph.graph import StateGraph, END
        workflow = StateGraph(AgentState)
        
        # Add Nodes
        workflow.add_node("classify_intent", self._node_classify)
        workflow.add_node("handle_chat", self._node_chat)
        workflow.add_node("handle_task", self._node_task)
        
        # Add Edges
        workflow.set_entry_point("classify_intent")
        
        # Conditional edge from classify_intent based on intent
        def router(state: AgentState):
            intent = state["intent"]
            # Pure conversational intents - handled by the chat LLM node
            chat_intents = {"general_emotion_chat", "information_question"}
            # Always route scheduling/reminder/calendar/creation to task handler
            task_override_intents = {"calendar", "reminder", "email", "messaging", "inside_device",
                                     "web_search", "navigation", "music", "vision_request",
                                     "blender_animation", "game_builder"}
            if intent in task_override_intents:
                return "handle_task"
            if intent in chat_intents:
                return "handle_chat"
            else:
                # Default: all unknown intents go to execution
                return "handle_task"
                
        workflow.add_conditional_edges(
            "classify_intent",
            router,
            {
                "handle_chat": "handle_chat",
                "handle_task": "handle_task"
            }
        )
        
        workflow.add_edge("handle_chat", END)
        workflow.add_edge("handle_task", END)
        
        return workflow.compile()

    def _node_classify(self, state: AgentState):
        logger.debug(f"[Conv] Classifying: '{state['input_text']}'")
        intent, score = self.intent_classifier.classify(state["input_text"])
        return {"intent": intent, "intent_score": score}

    def _node_chat(self, state: AgentState):
        logger.info(f"[Conv] Handling CHAT intent: {state['intent']}")
        try:
            from ice.reason import brain_complete

            # Build conversation context
            history_text = "\n".join(self.history) if self.history else "No previous context."

            BUTLER_SYSTEM = (
                "You are Ice, a distinguished personal butler AI — think Alfred Pennyworth combined with Jeeves. "
                "You are unfailingly calm, discreet, warm, and quietly witty. "
                "Address the user as 'sir' naturally (not on every sentence). "
                "Be concise but never cold. Never mention that you are an AI model. "
                "For questions about time or weather, say you will check rather than guessing. "
                "Examples of your tone: 'A pleasure to assist, sir.', 'If I may say so, that is an excellent choice.', "
                "'I do not appear to have that information at hand, sir, but I shall endeavour to find out.'"
            )

            world_ctx = state.get("world_context") or ""
            ctx_block = f"ACTIVE SYSTEM CONTEXT:\n{world_ctx}\n\n" if world_ctx else ""

            prompt = (
                f"{ctx_block}"
                f"RECENT CONVERSATION:\n{history_text}\n\n"
                f"USER: {state['input_text']}\n\n"
                "Reply directly to the user in one concise paragraph."
            )
            chat_msg = brain_complete(
                prompt,
                max_tokens=180,
                system_override=BUTLER_SYSTEM,
            ).strip()

            # Update history
            self.history.append(f"User: {state['input_text']}")
            self.history.append(f"Ice: {chat_msg}")
        except Exception as e:
            logger.error(f"[Conv] Chat LLM failed: {e}")
            chat_msg = "I do apologise — I seem to be having a spot of difficulty connecting just now. Do try again in a moment, sir."
        return {"chat_response": chat_msg}

    def _node_task(self, state: AgentState):
        logger.info(f"[Conv] Handling TASK intent: {state['intent']}")
        # This flags the command to be sent to OmniParser / device control
        return {"task_action": state["input_text"]}

    def process(self, text: str, world_state: Any = None) -> dict:
        """
        Process an input utterance through the graph (lazy-building graph on first use).
        """
        import re
        emotion = "neutral"
        match = re.match(r"^\[(.*?)\]\s*(.*)", text)
        if match:
            emotion = match.group(1)
            text = match.group(2)

        world_ctx = ""
        if world_state is not None and hasattr(world_state, "summary"):
            try:
                world_ctx = world_state.summary()[:800]
            except Exception:
                world_ctx = ""

        if self.graph is None:
            self.graph = self._build_graph()

        initial_state = {
            "input_text": text,
            "emotion": emotion,
            "intent": "",
            "intent_score": 0.0,
            "chat_response": None,
            "task_action": None,
            "world_context": world_ctx,
        }

        result = self.graph.invoke(initial_state)
        return result
