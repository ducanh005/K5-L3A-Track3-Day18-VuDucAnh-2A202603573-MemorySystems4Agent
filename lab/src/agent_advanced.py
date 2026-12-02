from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from config import LabConfig, load_config
from memory_store import (
    CompactMemoryManager,
    UserProfileStore,
    answer_from_facts,
    estimate_tokens,
    extract_profile_updates,
    is_question_or_recall,
)
from model_provider import build_chat_model
from vi_text import split_sentences


@dataclass
class AgentContext:
    user_id: str
    memory_path: str


class AdvancedAgent:
    """Agent B: within-session recent messages + persistent `User.md` + compact memory."""

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.profile_store = UserProfileStore(self.config.state_dir / "profiles")
        self.compact_memory = CompactMemoryManager(
            threshold_tokens=self.config.compact_threshold_tokens,
            keep_messages=self.config.compact_keep_messages,
        )
        self.thread_tokens: dict[str, int] = {}
        self.thread_prompt_tokens: dict[str, int] = {}
        self._thread_scoped_keys: dict[str, set[str]] = {}
        self.langchain_agent = None

    def _scoped_thread_id(self, user_id: str, thread_id: str) -> str:
        """Isolate compact-memory threads per user even when `thread_id` names match."""

        scoped = f"{len(user_id)}:{user_id}:{thread_id}"
        self._thread_scoped_keys.setdefault(thread_id, set()).add(scoped)
        return scoped

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Route to deterministic offline path (core requirement)."""

        return self._reply_offline(user_id, thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        return self.thread_tokens.get(thread_id, 0)

    def prompt_token_usage(self, thread_id: str) -> int:
        return self.thread_prompt_tokens.get(thread_id, 0)

    def memory_file_size(self, user_id: str) -> int:
        return self.profile_store.file_size(user_id)

    def compaction_count(self, thread_id: str) -> int:
        keys = self._thread_scoped_keys.get(thread_id)
        if not keys:
            return 0
        return sum(self.compact_memory.compaction_count(key) for key in keys)

    def _reply_offline(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        # 1-2. Extract stable profile facts and persist to User.md on disk.
        updates = extract_profile_updates(message)
        if updates:
            self.profile_store.upsert_facts(user_id, updates)

        # 3. Append current user turn to user-scoped compact memory.
        scoped_id = self._scoped_thread_id(user_id, thread_id)
        self.compact_memory.append(scoped_id, "user", message)

        # 4. Measure prompt context (User.md + compact summary + recent kept messages).
        prompt_tokens = self._estimate_prompt_context_tokens(user_id, thread_id)

        # 5. Generate deterministic answer using persisted profile and thread context.
        response_text = self._offline_response(user_id, thread_id, message)

        # 6. Append assistant response and update per-thread counters.
        self.compact_memory.append(scoped_id, "assistant", response_text)
        self.thread_prompt_tokens[thread_id] = self.thread_prompt_tokens.get(thread_id, 0) + prompt_tokens
        turn_tokens = estimate_tokens(message) + estimate_tokens(response_text)
        self.thread_tokens[thread_id] = self.thread_tokens.get(thread_id, 0) + turn_tokens

        return {
            "response": response_text,
            "prompt_tokens": prompt_tokens,
            "mode": "offline",
        }

    def _estimate_prompt_context_tokens(self, user_id: str, thread_id: str) -> int:
        profile_text = self.profile_store.read_text(user_id)
        ctx = self.compact_memory.context(self._scoped_thread_id(user_id, thread_id))
        summary_text = str(ctx.get("summary", ""))
        recent_messages: list[dict[str, str]] = ctx.get("messages", [])  # type: ignore[assignment]
        recent_tokens = sum(estimate_tokens(m.get("content", "")) for m in recent_messages)
        return estimate_tokens(profile_text) + estimate_tokens(summary_text) + recent_tokens

    def _offline_response(self, user_id: str, thread_id: str, message: str) -> str:
        # Always read persisted facts directly from disk so restarted instances recall accurately.
        facts = self.profile_store.facts(user_id)
        _ = self.compact_memory.context(self._scoped_thread_id(user_id, thread_id))

        has_question = any(is_question_or_recall(sent) for sent in split_sentences(message))
        if has_question:
            recalled = answer_from_facts(facts, message)
            if recalled:
                return recalled
            return "Mình chưa ghi nhận thông tin đó trong hồ sơ của bạn."

        return "Mình đã ghi nhận và cập nhật ngữ cảnh cho bạn."

    def _maybe_build_langchain_agent(self):
        """Optional live-mode builder (not used in deterministic offline core)."""

        raise NotImplementedError
