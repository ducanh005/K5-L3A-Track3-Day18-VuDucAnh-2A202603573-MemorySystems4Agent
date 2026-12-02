from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from config import LabConfig, load_config
from memory_store import (
    answer_from_facts,
    apply_fact_updates,
    estimate_tokens,
    extract_profile_updates,
    is_question_or_recall,
)
from model_provider import build_chat_model
from vi_text import split_sentences


@dataclass
class SessionState:
    messages: list[dict[str, str]] = field(default_factory=list)
    token_usage: int = 0
    prompt_tokens_processed: int = 0


class BaselineAgent:
    """Agent A: within-session memory only, no persistent `User.md` and no compaction."""

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.sessions: dict[str, SessionState] = {}
        self.langchain_agent = None

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Return deterministic offline response (ignores `user_id` for persistent memory)."""

        _ = user_id  # Baseline must never persist or share facts across threads via user_id.
        return self._reply_offline(thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        session = self.sessions.get(thread_id)
        return session.token_usage if session else 0

    def prompt_token_usage(self, thread_id: str) -> int:
        session = self.sessions.get(thread_id)
        return session.prompt_tokens_processed if session else 0

    def compaction_count(self, thread_id: str) -> int:
        # Baseline has no compact memory.
        return 0

    def memory_file_size(self, user_id: str) -> int:
        # Baseline has no persistent memory file, so memory growth is always 0.
        return 0

    def _reply_offline(self, thread_id: str, message: str) -> dict[str, Any]:
        session = self.sessions.setdefault(thread_id, SessionState())
        session.messages.append({"role": "user", "content": message})

        # Baseline sends the full un-compacted thread history + current message each turn.
        prompt_tokens = sum(estimate_tokens(m["content"]) for m in session.messages)

        thread_facts: dict[str, str] = {}
        for item in session.messages:
            if item["role"] == "user":
                updates = extract_profile_updates(item["content"])
                if updates:
                    thread_facts = apply_fact_updates(thread_facts, updates)

        has_question = any(is_question_or_recall(sent) for sent in split_sentences(message))
        if has_question:
            recalled = answer_from_facts(thread_facts, message)
            response_text = (
                recalled
                if recalled
                else "Mình không có thông tin từ các phiên trước nên chưa biết câu trả lời."
            )
        else:
            response_text = "Mình đã ghi nhận nội dung trong phiên hiện tại."

        session.messages.append({"role": "assistant", "content": response_text})
        session.prompt_tokens_processed += prompt_tokens
        session.token_usage += estimate_tokens(message) + estimate_tokens(response_text)

        return {
            "response": response_text,
            "prompt_tokens": prompt_tokens,
            "mode": "offline",
        }

    def _maybe_build_langchain_agent(self):
        """Optional live-mode builder (not used in deterministic offline core)."""

        raise NotImplementedError
