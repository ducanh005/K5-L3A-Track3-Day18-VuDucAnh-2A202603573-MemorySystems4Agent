from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import unicodedata

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
import benchmark
from config import load_config
from memory_store import CompactMemoryManager, UserProfileStore, estimate_tokens


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text).casefold()


def make_config(tmp_path: Path):
    """Build an isolated offline LabConfig with a low compaction threshold for fast testing."""

    root = Path(__file__).resolve().parents[3]
    base = load_config(root)
    return replace(
        base,
        state_dir=tmp_path / "state",
        compact_threshold_tokens=80,
        compact_keep_messages=2,
        live_mode=False,
    )


def test_user_markdown_read_write_edit(tmp_path: Path) -> None:
    """Verify `User.md` supports isolated creation, exact first-occurrence edit, and missing search handling."""

    store = UserProfileStore(tmp_path / "profiles")
    assert store.read_text("minh_tuan") == ""
    assert store.file_size("minh_tuan") == 0

    profile_path = store.write_text("minh_tuan", "Sống ở Cần Thơ, quê Cần Thơ.")
    store.write_text("thu_ha", "Sống ở Vinh.")

    assert profile_path == store.path_for("minh_tuan")
    assert profile_path != store.path_for("thu_ha")
    assert store.edit_text("minh_tuan", "Cần Thơ", "Quy Nhơn") is True
    assert store.read_text("minh_tuan") == "Sống ở Quy Nhơn, quê Cần Thơ."
    assert store.edit_text("minh_tuan", "không tồn tại", "Huế") is False
    assert store.read_text("thu_ha") == "Sống ở Vinh."
    assert store.file_size("minh_tuan") == len("Sống ở Quy Nhơn, quê Cần Thơ.".encode("utf-8"))


def test_compact_trigger(tmp_path: Path) -> None:
    """Verify long threads trigger compaction, preserve exact recent messages, and keep prior summary facts."""

    _ = tmp_path
    manager = CompactMemoryManager(threshold_tokens=80, keep_messages=2)
    manager.append("thread_alpha", "user", "Mình tên là Minh Tuấn.")
    for idx in range(14):
        manager.append(
            "thread_alpha",
            "user",
            f"Ghi chú dài số {idx} về tối ưu pipeline và kiểm thử hệ thống bộ nhớ cho agent. " * 6,
        )

    ctx = manager.context("thread_alpha")
    assert manager.compaction_count("thread_alpha") >= 2
    assert ctx["compactions"] == manager.compaction_count("thread_alpha")
    assert len(ctx["messages"]) == 2
    assert "Ghi chú dài số 12" in ctx["messages"][0]["content"]
    assert "Ghi chú dài số 13" in ctx["messages"][1]["content"]
    assert "minh tuấn" in _norm(str(ctx["summary"]))
    assert manager.compaction_count("thread_other") == 0


def test_cross_session_recall(tmp_path: Path) -> None:
    """Verify Advanced recalls across restart and corrects facts while Baseline forgets in fresh threads."""

    cfg = make_config(tmp_path)
    base = BaselineAgent(cfg, force_offline=True)
    adv = AdvancedAgent(cfg, force_offline=True)

    training_turns = [
        "Mình tên là Minh Tuấn. Mình đang sống ở Cần Thơ và làm data engineer.",
        "Mình không còn ở Cần Thơ, giờ mình chuyển sang sống ở Quy Nhơn.",
        "Mình không còn làm data engineer nữa, giờ chuyển sang làm AI engineer.",
        "Hà Nội chỉ là nơi đi họp, mình không sống ở đó.",
        "Product owner chỉ là câu đùa, nghề của mình vẫn là AI engineer.",
        "Mình thích uống trà đào cam sả. Mình thích ăn bún bò.",
        "Mình nuôi một chú mèo tên Mít.",
    ]
    for turn in training_turns:
        base.reply("minh_tuan", "session_1", turn)
        adv.reply("minh_tuan", "session_1", turn)

    # Baseline remembers in the same thread, but forgets in a brand-new thread.
    base_same = _norm(base.reply("minh_tuan", "session_1", "Mình tên gì?")["response"])
    base_fresh = _norm(base.reply("minh_tuan", "session_2", "Hiện tại mình tên gì, ở đâu và làm nghề gì?")["response"])
    assert "minh tuấn" in base_same
    assert "minh tuấn" not in base_fresh and "quy nhơn" not in base_fresh

    # Recreate AdvancedAgent from the same state_dir to confirm disk persistence, not RAM state.
    restarted = AdvancedAgent(cfg, force_offline=True)
    adv_fresh = _norm(
        restarted.reply(
            "minh_tuan",
            "session_2",
            "Hiện tại mình tên gì, ở đâu, làm nghề gì, thích uống gì và nuôi con gì?",
        )["response"]
    )
    assert "minh tuấn" in adv_fresh
    assert "quy nhơn" in adv_fresh
    assert "ai engineer" in adv_fresh
    assert "trà đào cam sả" in adv_fresh
    assert "mèo tên mít" in adv_fresh
    assert "cần thơ" not in adv_fresh
    assert "hà nội" not in adv_fresh
    assert "data engineer" not in adv_fresh
    assert "product owner" not in adv_fresh


def test_compact_reduces_prompt_load_on_long_thread(tmp_path: Path) -> None:
    """Compare cumulative prompt tokens of Baseline vs Advanced on a long thread."""

    cfg = make_config(tmp_path)
    base = BaselineAgent(cfg, force_offline=True)
    adv = AdvancedAgent(cfg, force_offline=True)

    for idx in range(28):
        text = (f"Bối cảnh kỹ thuật dài lượt {idx} về đánh giá bộ nhớ và quản lý ngữ cảnh. " * 7).strip()
        base.reply("reader_x", "long_thread", text)
        adv.reply("reader_x", "long_thread", text)

    assert adv.compaction_count("long_thread") >= 2
    assert base.compaction_count("long_thread") == 0
    assert 0 < adv.prompt_token_usage("long_thread") < base.prompt_token_usage("long_thread")


def test_same_thread_id_user_isolation(tmp_path: Path) -> None:
    """Two different users sharing the exact same thread_id must never share User.md or compact context."""

    cfg = make_config(tmp_path)
    adv = AdvancedAgent(cfg, force_offline=True)

    adv.reply("user_alpha", "shared_tid", "Mình tên là Bảo Ngọc. Mình ở Vũng Tàu.")
    adv.reply("user_beta", "shared_tid", "Mình tên là Quốc Huy. Mình ở Hải Phòng.")

    ans_alpha = _norm(adv.reply("user_alpha", "fresh_tid_a", "Mình tên gì và ở đâu?")["response"])
    ans_beta = _norm(adv.reply("user_beta", "fresh_tid_b", "Mình tên gì và ở đâu?")["response"])

    assert "bảo ngọc" in ans_alpha and "vũng tàu" in ans_alpha
    assert "quốc huy" not in ans_alpha and "hải phòng" not in ans_alpha
    assert "quốc huy" in ans_beta and "hải phòng" in ans_beta
    assert "bảo ngọc" not in ans_beta and "vũng tàu" not in ans_beta
    assert estimate_tokens(adv.profile_store.read_text("user_alpha")) > 0


def test_benchmark_reproducibility_with_clean_state(tmp_path: Path) -> None:
    """Running benchmark twice with independent clean states produces identical metrics."""

    root = Path(__file__).resolve().parents[3]
    convs = benchmark.load_conversations(root / "lab/raw-data/conversations.json")[:3]

    rows = []
    for run_idx in range(2):
        cfg = replace(make_config(tmp_path / f"run_{run_idx}"), compact_threshold_tokens=600, compact_keep_messages=4)
        agent = AdvancedAgent(cfg, force_offline=True)
        rows.append(benchmark.run_agent_benchmark("Advanced", agent, convs, cfg))

    assert rows[0] == rows[1]
    assert rows[0].recall_score == 1.0
    assert rows[0].memory_growth_bytes > 0
