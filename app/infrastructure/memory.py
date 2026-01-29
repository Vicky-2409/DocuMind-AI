from collections import defaultdict
from threading import Lock

from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.messages import AIMessage, HumanMessage

from app.config import Settings


class SessionMemoryManager:
    """Per-session conversational memory using a sliding window."""

    def __init__(self, settings: Settings):
        self.window_size = settings.memory_window_size
        self._sessions: dict[str, InMemoryChatMessageHistory] = defaultdict(
            InMemoryChatMessageHistory
        )
        self._lock = Lock()

    def get_history_text(self, session_id: str) -> str:
        with self._lock:
            history = self._sessions[session_id].messages
            if not history:
                return "No prior conversation."

            recent = history[-(self.window_size * 2) :]
            lines: list[str] = []
            for msg in recent:
                if isinstance(msg, HumanMessage):
                    lines.append(f"User: {msg.content}")
                elif isinstance(msg, AIMessage):
                    lines.append(f"Assistant: {msg.content}")
            return "\n".join(lines) if lines else "No prior conversation."

    def add_exchange(self, session_id: str, question: str, answer: str) -> None:
        with self._lock:
            history = self._sessions[session_id]
            history.add_user_message(question)
            history.add_ai_message(answer)

            max_messages = self.window_size * 2
            if len(history.messages) > max_messages:
                history.messages = history.messages[-max_messages:]

    def clear_session(self, session_id: str) -> None:
        with self._lock:
            self._sessions.pop(session_id, None)
