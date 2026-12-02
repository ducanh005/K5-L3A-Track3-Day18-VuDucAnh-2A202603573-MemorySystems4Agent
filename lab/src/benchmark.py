from __future__ import annotations

from dataclasses import dataclass, replace
import json
from pathlib import Path
import tempfile
from typing import Any
import unicodedata

from tabulate import tabulate

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config


@dataclass
class BenchmarkRow:
    agent_name: str
    agent_tokens_only: int
    prompt_tokens_processed: int
    recall_score: float
    response_quality: float
    memory_growth_bytes: int
    compactions: int


def _norm_text(text: str) -> str:
    return unicodedata.normalize("NFC", text or "").casefold()


def load_conversations(path: Path) -> list[dict[str, Any]]:
    """Read JSON benchmark conversations from disk."""

    return json.loads(path.read_text(encoding="utf-8"))


def recall_points(answer: str, expected: list[str]) -> float:
    """Return 1.0 if all expected substrings match, 0.5 for partial, 0.0 for none/empty."""

    if not expected:
        return 0.0
    norm_answer = _norm_text(answer)
    hits = sum(1 for item in expected if _norm_text(item) in norm_answer)
    if hits == len(expected):
        return 1.0
    if hits > 0:
        return 0.5
    return 0.0


def heuristic_quality(answer: str, expected: list[str]) -> float:
    """Lightweight deterministic quality heuristic in [0, 5] for offline evaluation.

    Formula:
    - Empty/whitespace response -> 0.0
    - Fact coverage (0.0–3.5): 3.5 * (matched expected facts / total expected facts)
    - Substance/honesty (0.5–1.0): 0.5 for explicit refusal with 0 matches;
      otherwise 1.0 if len(answer) >= 12 else 0.5
    - Conciseness (0.25–0.5): 0.5 if 10 <= len(answer) <= 400 else 0.25
    """

    cleaned = unicodedata.normalize("NFC", answer or "").strip()
    if not cleaned:
        return 0.0

    norm_answer = cleaned.casefold()
    hits = sum(1 for item in expected if _norm_text(item) in norm_answer)
    coverage = 3.5 * (hits / len(expected)) if expected else 0.0

    refusal_cues = ("chưa biết", "không có thông tin", "chưa ghi nhận", "không biết")
    is_refusal = any(cue in norm_answer for cue in refusal_cues)
    substance = 0.5 if (is_refusal and hits == 0) else (1.0 if len(cleaned) >= 12 else 0.5)
    conciseness = 0.5 if 10 <= len(cleaned) <= 400 else 0.25

    score = min(5.0, max(0.0, coverage + substance + conciseness))
    return round(score, 2)


def run_agent_benchmark(agent_name: str, agent, conversations: list[dict[str, Any]], config) -> BenchmarkRow:
    """Evaluate one agent sequentially over conversations with fresh recall threads."""

    _ = config
    user_ids = list(dict.fromkeys(str(conv["user_id"]) for conv in conversations))
    initial_memory = sum(agent.memory_file_size(uid) for uid in user_ids)

    thread_ids: list[str] = []
    recall_scores: list[float] = []
    quality_scores: list[float] = []

    for conv_idx, conv in enumerate(conversations):
        user_id = str(conv["user_id"])
        conv_id = str(conv["id"])
        train_thread = f"{conv_id}__train_{conv_idx}"
        thread_ids.append(train_thread)

        for turn in conv.get("turns", []):
            agent.reply(user_id, train_thread, str(turn))

        for q_idx, item in enumerate(conv.get("recall_questions", [])):
            recall_thread = f"{conv_id}__recall_{conv_idx}_{q_idx}"
            thread_ids.append(recall_thread)
            question = str(item["question"])
            expected = [str(x) for x in item.get("expected_contains", [])]

            result = agent.reply(user_id, recall_thread, question)
            answer = str(result.get("response", ""))

            recall_scores.append(recall_points(answer, expected))
            quality_scores.append(heuristic_quality(answer, expected))

    agent_tokens = sum(agent.token_usage(tid) for tid in thread_ids)
    prompt_tokens = sum(agent.prompt_token_usage(tid) for tid in thread_ids)
    compactions = sum(agent.compaction_count(tid) for tid in thread_ids)
    final_memory = sum(agent.memory_file_size(uid) for uid in user_ids)

    avg_recall = round(sum(recall_scores) / len(recall_scores), 2) if recall_scores else 0.0
    avg_quality = round(sum(quality_scores) / len(quality_scores), 2) if quality_scores else 0.0

    return BenchmarkRow(
        agent_name=agent_name,
        agent_tokens_only=int(agent_tokens),
        prompt_tokens_processed=int(prompt_tokens),
        recall_score=avg_recall,
        response_quality=avg_quality,
        memory_growth_bytes=int(final_memory - initial_memory),
        compactions=int(compactions),
    )


def format_rows(rows: list[BenchmarkRow]) -> str:
    """Format benchmark rows as a markdown table with the required 6 metrics."""

    headers = [
        "Agent",
        "Agent tokens only",
        "Prompt tokens processed",
        "Cross-session recall",
        "Response quality",
        "Memory growth (bytes)",
        "Compactions",
    ]
    table_data = [
        [
            row.agent_name,
            row.agent_tokens_only,
            row.prompt_tokens_processed,
            f"{row.recall_score:.2f}",
            f"{row.response_quality:.2f}",
            row.memory_growth_bytes,
            row.compactions,
        ]
        for row in rows
    ]
    return tabulate(table_data, headers=headers, tablefmt="github", disable_numparse=True)


def _run_suite(conversations: list[dict[str, Any]], base_config) -> list[BenchmarkRow]:
    with tempfile.TemporaryDirectory() as tmp_dir:
        suite_config = replace(base_config, state_dir=Path(tmp_dir), live_mode=False)
        baseline = BaselineAgent(suite_config, force_offline=True)
        advanced = AdvancedAgent(suite_config, force_offline=True)
        return [
            run_agent_benchmark("Baseline", baseline, conversations, suite_config),
            run_agent_benchmark("Advanced", advanced, conversations, suite_config),
        ]


def main() -> None:
    """Run Standard and Long-Context Stress benchmarks with isolated temporary state."""

    root = Path(__file__).resolve().parents[2]
    config = load_config(root)

    standard = load_conversations(config.data_dir / "conversations.json")
    stress = load_conversations(config.data_dir / "advanced_long_context.json")

    std_turns = sum(len(c.get("turns", [])) for c in standard)
    std_recalls = sum(len(c.get("recall_questions", [])) for c in standard)
    str_turns = sum(len(c.get("turns", [])) for c in stress)
    str_recalls = sum(len(c.get("recall_questions", [])) for c in stress)

    standard_rows = _run_suite(standard, config)
    stress_rows = _run_suite(stress, config)

    print(
        f"## Standard Benchmark ({len(standard)} conversations, {std_turns} turns, {std_recalls} recall questions)"
    )
    print(format_rows(standard_rows))
    print()
    print(
        f"## Long-Context Stress Benchmark ({len(stress)} conversation, {str_turns} turns, {str_recalls} recall questions)"
    )
    print(format_rows(stress_rows))


if __name__ == "__main__":
    main()
