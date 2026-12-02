from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
from pathlib import Path
import re
import unicodedata

from vi_text import find_known_locations, normalize_text, split_sentences

# Schema gợi ý (CHO SẴN): các field mà câu hỏi recall trong `lab/raw-data/` cần tới.
# Không bắt buộc lưu đúng dạng key-value này (lưu câu khẳng định nguyên văn rồi truy xuất
# theo từ khoá cũng được); tách fact thành field có cấu trúc là hướng bonus "Entity extraction".
PROFILE_FIELDS = {
    "name": "Tên",
    "location": "Nơi ở hiện tại",
    "profession": "Nghề nghiệp hiện tại",
    "response_style": "Style trả lời mong muốn",
    "interests": "Mối quan tâm kỹ thuật",
    "favorite_drink": "Đồ uống yêu thích",
    "favorite_food": "Món ăn yêu thích",
    "pet": "Thú cưng",
}

_SINGULAR_FIELDS = frozenset({"name", "location", "profession", "favorite_drink", "favorite_food", "pet"})
_ADDITIVE_FIELDS = frozenset({"response_style", "interests"})
_WINDOWS_RESERVED = frozenset(
    {"con", "prn", "aux", "nul"}
    | {f"com{i}" for i in range(1, 10)}
    | {f"lpt{i}" for i in range(1, 10)}
)

_QUESTION_MARKERS = (
    "là gì",
    "ở đâu",
    "tên gì",
    "làm nghề gì",
    "nghề gì",
    "con gì",
    "nuôi gì",
    "phải không",
    "đúng không",
    "như thế nào",
    "ra sao",
    "thế nào",
    "có biết",
    "có nhớ",
    "thử nhớ lại",
    "nhớ lại xem",
    "tóm tắt",
    "mô tả ngắn gọn mình",
    "mình là ai",
)

_QUESTION_REGEXES = (
    re.compile(r"\bcó\s+(?:sống\s+ở|ở|còn\s+ở|làm)\b[^.?!\n]*\bkhông\b", re.IGNORECASE),
    re.compile(r"\bcòn\s+ở\b[^.?!\n]*\bkhông\b", re.IGNORECASE),
    re.compile(r"\bnhắc\s+lại\b(?!\s+lần\s+cuối)", re.IGNORECASE),
)

_NEGATION_NOISE_MARKERS = (
    "chỉ là câu đùa",
    "câu đùa",
    "đùa với",
    "nói đùa",
    "không còn",
    "không sống",
    "không ở",
    "không làm",
    "không phải",
    "chưa chuyển đi",
    "đừng nói",
    "đừng lấy",
    "đừng đổi",
    "thông tin cũ",
    "ví dụ cũ",
    "tạm thời cho cuộc",
    "lúc đầu mình nói",
    "trước đây mình",
    "nhưng thực ra",
)

_TEMPORARY_LOCATION_MARKERS = (
    "chỉ là nơi",
    "đi họp",
    "bay ra họp",
    "công tác",
    "du lịch",
    "ghé qua",
    "tham quan",
    "quán cà phê",
)

_CONTRAST_TAIL_RE = re.compile(
    r"\b(?:chứ không|chứ đừng|dù trước đó|mặc dù trước đó|thay vì)\b",
    re.IGNORECASE,
)

_NON_JOB_WORDS = {
    "gì",
    "việc",
    "nghiệp",
    "mới",
    "cũ",
    "hiện",
    "hiện tại",
    "ổn định",
    "sạch",
    "bài",
    "đúng",
    "sai",
    "nhỏ",
    "lớn",
    "mất",
    "nhiều",
    "thêm",
    "lại",
    "hơn",
    "tốt",
    "hợp",
    "chủ",
    "mẫu",
    "được",
    "người",
    "nước",
    "báo cáo",
    "benchmark",
    "user.md",
    "test",
    "code",
}

_KNOWN_ROLE_PREFIXES = (
    "kỹ sư",
    "lập trình viên",
    "nhà phát triển",
    "bác sĩ",
    "giáo viên",
    "giảng viên",
    "sinh viên",
    "nghiên cứu",
    "chuyên gia",
    "quản lý",
    "giám đốc",
    "phân tích",
    "kiến trúc sư",
    "designer",
    "developer",
    "engineer",
    "scientist",
    "analyst",
    "architect",
    "researcher",
    "manager",
    "lead",
)

_DRINK_HINTS = (
    "cà phê",
    "ca phe",
    "trà",
    "matcha",
    "sinh tố",
    "nước ép",
    "bạc xỉu",
    "latte",
    "espresso",
    "americano",
    "cacao",
    "sữa",
    "bia",
    "rượu",
    "nước cam",
    "nước ngọt",
)

_FOOD_HINTS = (
    "mì quảng",
    "phở",
    "bún",
    "cơm",
    "bánh mì",
    "bánh xèo",
    "hủ tiếu",
    "cháo",
    "lẩu",
    "gỏi",
    "sushi",
    "pizza",
    "pasta",
    "ramen",
    "cá",
    "thịt",
)

_STYLE_KEYWORDS = (
    "ngắn",
    "gọn",
    "bullet",
    "ví dụ",
    "thực tế",
    "thực chiến",
    "rõ ý",
    "cấu trúc",
    "trade-off",
    "so sánh",
    "định lượng",
    "số liệu",
    "chi tiết",
    "từng bước",
    "dễ hiểu",
    "rút pattern",
    "pattern",
)


def _fold(text: str) -> str:
    return normalize_text(text).casefold()


def estimate_tokens(text: str) -> int:
    """Estimate token count deterministically from normalized character length."""

    cleaned = normalize_text(text or "")
    if not cleaned:
        return 0
    return max(1, (len(cleaned) + 3) // 4)


@dataclass
class UserProfileStore:
    """Persistent storage for `User.md`."""

    root_dir: Path

    def path_for(self, user_id: str) -> Path:
        if not isinstance(user_id, str):
            raise ValueError("user_id must be a string")
        raw = normalize_text(user_id)
        if not raw or raw in {".", ".."} or any(ch in raw for ch in ("/", "\\", ":", "\x00")) or ".." in raw:
            raise ValueError(f"Unsafe user_id: {user_id!r}")

        # Keep lowercase safe ids readable; hash anything else so Windows case-folding
        # or Unicode normalization never causes two distinct user IDs to share one file.
        if re.fullmatch(r"[a-z0-9_-]+", raw) and raw not in _WINDOWS_RESERVED:
            safe_dir = raw
        else:
            ascii_part = unicodedata.normalize("NFKD", raw).encode("ascii", "ignore").decode("ascii")
            slug = re.sub(r"[^a-z0-9_-]+", "_", ascii_part.lower()).strip("_") or "user"
            digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:8]
            safe_dir = f"{slug[:40]}_{digest}"

        target = self.root_dir / safe_dir / "User.md"
        if not target.resolve().is_relative_to(self.root_dir.resolve()):
            raise ValueError(f"Resolved path escapes profile root: {target}")
        return target

    def read_text(self, user_id: str) -> str:
        path = self.path_for(user_id)
        if not path.exists():
            return ""
        return path.read_bytes().decode("utf-8")

    def write_text(self, user_id: str, content: str) -> Path:
        path = self.path_for(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content.encode("utf-8"))
        return path

    def edit_text(self, user_id: str, search_text: str, replacement: str) -> bool:
        if not search_text:
            return False
        path = self.path_for(user_id)
        if not path.exists():
            return False
        current = path.read_bytes().decode("utf-8")
        if search_text not in current:
            return False
        updated = current.replace(search_text, replacement, 1)
        self.write_text(user_id, updated)
        return True

    def file_size(self, user_id: str) -> int:
        path = self.path_for(user_id)
        if not path.exists():
            return 0
        return path.stat().st_size

    def _raw_fact_lines(self, user_id: str) -> tuple[str, dict[str, tuple[str, str]]]:
        """Read `User.md` from disk and return `(raw_text, {key: (raw_line, normalized_value)})`."""

        raw_text = self.read_text(user_id)
        parsed: dict[str, tuple[str, str]] = {}
        line_re = re.compile(r"^\s*-\s*\*\*([a-z0-9_]+)\*\*(?:\s*\([^)]*\))?\s*:\s*(.+?)\s*$")
        for line in raw_text.splitlines():
            match = line_re.match(line)
            if match:
                key, value = match.group(1), normalize_text(match.group(2))
                if value:
                    parsed[key] = (line, value)
        return raw_text, parsed

    def facts(self, user_id: str) -> dict[str, str]:
        """Return parsed profile facts directly from `User.md` on disk."""

        _, parsed = self._raw_fact_lines(user_id)
        return {key: val for key, (_, val) in parsed.items()}

    def upsert_facts(self, user_id: str, updates: dict[str, str]) -> Path | None:
        """Persist extracted facts into `User.md`, replacing singular fields and merging additive ones."""

        cleaned_updates = {k: normalize_text(v) for k, v in updates.items() if normalize_text(v)}
        if not cleaned_updates:
            return None

        raw_text, existing = self._raw_fact_lines(user_id)
        if not raw_text.strip():
            self.write_text(user_id, f"# User Profile: {normalize_text(user_id)}\n\n")

        to_append: list[str] = []
        for key, new_val in cleaned_updates.items():
            label = PROFILE_FIELDS.get(key, key)
            if key in existing:
                old_line, old_val = existing[key]
                merged_val = _merge_field_value(key, old_val, new_val)
                if merged_val == old_val:
                    continue
                new_line = f"- **{key}** ({label}): {merged_val}"
                self.edit_text(user_id, old_line, new_line)
            else:
                merged_val = _merge_field_value(key, "", new_val)
                to_append.append(f"- **{key}** ({label}): {merged_val}")

        if to_append:
            latest = self.read_text(user_id)
            prefix = latest if (not latest or latest.endswith("\n")) else latest + "\n"
            self.write_text(user_id, prefix + "\n".join(to_append) + "\n")

        return self.path_for(user_id)


def _split_facets(text: str) -> list[str]:
    """Split comma/conjunction-separated preferences into clean atomic facets."""

    parts = re.split(r"\s*,\s*|\s+và\s+", normalize_text(text))
    return [p.strip(" .;:") for p in parts if p and p.strip(" .;:")]


def _merge_field_value(key: str, old_val: str, new_val: str) -> str:
    """Combine old and new values according to whether the field is singular or additive."""

    if key in _SINGULAR_FIELDS or not old_val:
        return new_val

    combined: list[str] = []
    seen: set[str] = set()
    for item in [*_split_facets(old_val), *_split_facets(new_val)]:
        folded = item.casefold()
        if folded in seen:
            continue
        # Avoid storing redundant shorter substring when a richer phrase covers it,
        # unless it is a concise standalone core facet.
        seen.add(folded)
        combined.append(item)

    max_items = 7 if key == "response_style" else 8
    max_chars = 220 if key == "response_style" else 200
    kept: list[str] = []
    for item in combined:
        candidate = ", ".join([*kept, item])
        if len(kept) >= max_items or (kept and len(candidate) > max_chars):
            break
        kept.append(item)
    return ", ".join(kept) if kept else new_val


def apply_fact_updates(facts: dict[str, str], updates: dict[str, str]) -> dict[str, str]:
    """Return updated fact dict applying singular replacement and additive merging."""

    merged = dict(facts)
    for key, raw_val in updates.items():
        val = normalize_text(raw_val)
        if not val:
            continue
        merged[key] = _merge_field_value(key, merged.get(key, ""), val)
    return merged


def is_question_or_recall(sentence: str) -> bool:
    """Return True when a sentence asks a question or requests recall rather than stating a fact."""

    norm = normalize_text(sentence)
    if not norm:
        return True
    if norm.endswith("?"):
        return True
    folded = norm.casefold()
    if any(marker in folded for marker in _QUESTION_MARKERS):
        return True
    if any(regex.search(folded) for regex in _QUESTION_REGEXES):
        return True
    # Imperative requests asking the agent to recall/list profile attributes without '?'
    if re.match(
        r"^(?:hãy |thử |bạn thử |bạn hãy )?(?:nói|kể|liệt kê|nhắc(?!\s+lại\s+lần\s+cuối)|tóm tắt|mô tả)\b",
        folded,
    ):
        return True
    return False


def _strip_contrast_tail(sentence: str) -> str:
    """Keep the affirmative clause before contrast negation markers like 'chứ không...'."""

    parts = _CONTRAST_TAIL_RE.split(sentence, maxsplit=1)
    return parts[0].strip(" ,;:")


def _clean_trailing_meta(text: str) -> str:
    cleaned = normalize_text(text).strip(" .,:;\"'")
    cleaned = re.split(
        r"\s+(?:vì\b|để\b|như cũ\b|như mình\b|khi có thể\b|khi nói về\b|khi giải thích\b|trong giai đoạn\b|vài tháng\b|nhưng\b|mỗi ngày\b|nữa\b|nhé\b|nha\b|ạ\b)",
        cleaned,
        maxsplit=1,
        flags=re.IGNORECASE,
    )[0]
    return cleaned.strip(" .,:;\"'")


def _has_negation_noise(clause: str) -> bool:
    folded = clause.casefold()
    return any(marker in folded for marker in _NEGATION_NOISE_MARKERS)


def _extract_name(clause: str) -> str | None:
    patterns = (
        r"\b(?:mình|tôi|em|anh|chị)\s+(?:tên\s+là|tên)\s+([^\d,.!?;:\n]+)",
        r"\btên\s+(?:của\s+)?(?:mình|tôi|em)\s+là\s+([^\d,.!?;:\n]+)",
        r"(?:^|[:;])\s*tên(?:\s+là)?\s+([^\d,.!?;:\n]+)",
    )
    for pattern in patterns:
        match = re.search(pattern, clause, flags=re.IGNORECASE)
        if not match:
            continue
        candidate = re.split(
            r"\s+(?:và|hiện|đang|ở|làm|thích|nên|nhưng)\b",
            match.group(1),
            maxsplit=1,
            flags=re.IGNORECASE,
        )[0].strip(" .,:;\"'")
        words = candidate.split()
        if 1 <= len(words) <= 4 and candidate.casefold() not in {"gì", "nào", "là gì"}:
            return candidate
    return None


def _extract_location(clause: str) -> str | None:
    folded = clause.casefold()
    if any(marker in folded for marker in _TEMPORARY_LOCATION_MARKERS):
        return None
    if _has_negation_noise(clause):
        return None

    # Explicit "từ <old> sang <new>" correction always selects the new destination.
    corr = re.search(
        r"(?:nơi ở|ở|sống|chuyển|cập nhật)[^.!?\n]*?\btừ\s+.+?\s+sang\s+(?:sống\s+)?(?:ở\s+)?([^,.!?\n]+)",
        clause,
        flags=re.IGNORECASE,
    )
    if corr:
        locs = find_known_locations(corr.group(1))
        if locs:
            return locs[0][0]
        candidate = _clean_trailing_meta(corr.group(1))
        if 1 <= len(candidate.split()) <= 4:
            return candidate

    # Residence cues (known locations take priority over arbitrary text).
    res_match = re.search(
        r"\b(?:đang\s+sinh\s+sống|sinh\s+sống|đang\s+sống|chuyển\s+sang\s+sống(?:\s+ở|\s+tại)?|chuyển\s+sang\s+(?:ở|tại)|chuyển\s+về|nơi\s+ở(?:\s+hiện\s+tại)?\s+(?:đã\s+)?(?:là|ở)|(?:mình|vẫn|hiện|đang)\s+ở)\s+(?:tại\s+|ở\s+)?([^.!?\n]+)",
        clause,
        flags=re.IGNORECASE,
    )
    if res_match:
        tail = res_match.group(1)
        locs = find_known_locations(tail)
        if locs:
            return locs[0][0]
        candidate = re.split(
            r"\s*(?:,|;| và |\bcho\b|\bđể\b|\bnhưng\b|\bchứ\b|\bnếu\b|\bvài\b|\btrong\b)",
            tail,
            maxsplit=1,
            flags=re.IGNORECASE,
        )[0].strip(" .,:;")
        words = candidate.split()
        # Require capitalized proper name for unseen locations to avoid capturing generic nouns.
        if 1 <= len(words) <= 4 and any(w[:1].isupper() for w in words):
            return candidate

    # "chuyển sang <KnownLocation>" or "làm việc ở <KnownLocation>" only counts when matching a known location.
    loc_cue = re.search(
        r"\b(?:chuyển\s+sang|làm\s+việc\s+(?:ở|tại))\s+([^,.!?\n]+)",
        clause,
        flags=re.IGNORECASE,
    )
    if loc_cue:
        locs = find_known_locations(loc_cue.group(1))
        if locs:
            return locs[0][0]

    return None


def _clean_profession(raw: str) -> str | None:
    candidate = re.split(
        r"\s*(?:,|;|\bcho\b|\btại\b|\bở\b|\bvới\b|\bđể\b|\bnhưng\b|\bnữa\b|\bnhé\b|\bchứ\b|\bkhông đổi\b|\bvì\b)",
        raw,
        maxsplit=1,
        flags=re.IGNORECASE,
    )[0].strip(" .,:;\"'")
    if not candidate:
        return None
    words = candidate.split()
    if len(words) > 6:
        return None
    if words[0].casefold() in _NON_JOB_WORDS or candidate.casefold() in _NON_JOB_WORDS:
        return None
    # Skip clause fragments that start with verbs/pronouns unrelated to a job title.
    if words[0].casefold() in {"mình", "bạn", "họ", "nó", "nhớ", "những", "cái", "chuyện"}:
        return None
    return candidate


def _extract_profession(clause: str) -> str | None:
    folded = clause.casefold()
    if _has_negation_noise(clause) or "giống case" in folded or "ví dụ" in folded:
        return None

    explicit_patterns = (
        r"\bnghề(?:\s+nghiệp)?(?:\s+(?:hiện\s+tại|mới|của\s+mình))?(?:\s+thì)?(?:\s+vẫn)?\s+(?:là|làm)\s+([^,.!?\n]+)",
        r"(?:^|[:,])\s*nghề(?:\s+nghiệp)?\s*(?:là|:)\s*([^,.!?\n]+)",
        r"(?:^|[:,])\s*nghề\s+(?!nghiệp\b)([^,.!?\n]+)",
        r"\bcông việc(?:\s+hiện\s+tại)?\s+(?:thì\s+)?(?:vẫn\s+)?là\s+([^,.!?\n]+)",
        r"\b(?:mình|giờ|hiện|và|đang|vẫn)\s+(?:đang\s+|vẫn\s+)?(?:chuyển\s+sang(?:\s+làm)?|làm\s+nghề|làm)\s+([^,.!?\n]+)",
        r"^\s*(?:đang|vẫn)\s+(?:làm|chuyển\s+sang(?:\s+làm)?)\s+([^,.!?\n]+)",
    )
    for pattern in explicit_patterns:
        match = re.search(pattern, clause, flags=re.IGNORECASE)
        if not match:
            continue
        cleaned = _clean_profession(match.group(1))
        # Ignore bare nouns like "nghiệp mới" if pattern matched "nghề nghiệp mới" without "là/:"
        if cleaned and not cleaned.casefold().startswith("nghiệp"):
            return cleaned

    role_match = re.search(r"\bmình\s+(?:vẫn\s+)?là\s+([^,.!?\n]+)", clause, flags=re.IGNORECASE)
    if role_match:
        cleaned = _clean_profession(role_match.group(1))
        if cleaned and any(hint in cleaned.casefold() for hint in _KNOWN_ROLE_PREFIXES):
            return cleaned

    return None


def _extract_favorite_drink(clause: str) -> str | None:
    explicit = re.search(
        r"\b(?:đồ uống|thức uống)\s+(?:yêu thích|ưa thích|ruột)(?:\s+của\s+mình)?\s+là\s+([^,.!?\n]+)",
        clause,
        flags=re.IGNORECASE,
    )
    if explicit:
        val = _clean_trailing_meta(explicit.group(1))
        if val:
            return val

    drink_verb = re.search(
        r"\b(?:mình\s+)?(?:thích\s+uống|vẫn\s+uống|hay\s+uống|thường\s+uống)\s+([^,.!?\n]+)",
        clause,
        flags=re.IGNORECASE,
    )
    if drink_verb:
        val = _clean_trailing_meta(drink_verb.group(1))
        if val and len(val.split()) <= 6:
            return val

    return None


def _extract_favorite_food(clause: str) -> str | None:
    explicit = re.search(
        r"\b(?:món ăn|món)\s+(?:yêu thích|ưa thích|ruột|khoái khẩu)(?:\s+của\s+mình)?\s+là\s+([^,.!?\n]+)",
        clause,
        flags=re.IGNORECASE,
    )
    if explicit:
        val = _clean_trailing_meta(explicit.group(1))
        if val:
            return val

    eat_ruot = re.search(
        r"\băn\s+([^,.!?\n]+?)\s+và\s+thấy\s+đúng\s+là\s+món\s+ruột\b",
        clause,
        flags=re.IGNORECASE,
    )
    if eat_ruot:
        val = _clean_trailing_meta(eat_ruot.group(1))
        if val:
            return val

    eat_like = re.search(r"\bthích\s+ăn\s+([^,.!?\n]+)", clause, flags=re.IGNORECASE)
    if eat_like:
        val = _clean_trailing_meta(eat_like.group(1))
        if val and len(val.split()) <= 6:
            return val

    return None


def _extract_pet(clause: str) -> str | None:
    if _has_negation_noise(clause):
        return None
    patterns = (
        r"\bnuôi\s+(?:một\s+)?(?:bé\s+|con\s+|chú\s+)?([^,.!?\n]+)",
        r"\bthú cưng(?:\s+của\s+mình)?\s+là\s+([^,.!?\n]+)",
        r"\bnhớ\s+(?:con|bé|chú)\s+((?:corgi|chó|mèo|cún|husky|poodle|shiba|golden|hamster|thỏ|vẹt)[^,.!?\n]*)",
    )
    for pattern in patterns:
        match = re.search(pattern, clause, flags=re.IGNORECASE)
        if not match:
            continue
        val = _clean_trailing_meta(match.group(1))
        if val and len(val.split()) <= 7:
            return val
    return None


def _extract_response_style(sentence: str) -> str | None:
    folded = sentence.casefold()
    if _has_negation_noise(sentence):
        return None
    if not any(kw in folded for kw in _STYLE_KEYWORDS):
        return None

    patterns = (
        r"\b(?:muốn|thích|ưu tiên)\s+(?:bạn\s+)?(?:trả lời|giải thích|câu trả lời|cách trình bày|cách giải thích|style trả lời)\s*(?:là|theo dạng|thành|gồm|:)?\s*([^.!?\n]+)",
        r"\b(?:hãy|cứ)\s+(?:trả lời|giải thích|giữ câu trả lời)\s*(?:thành|theo dạng)?\s*([^.!?\n]+)",
        r"\bstyle\s+trả lời(?:\s+cũng\s+vẫn\s+giữ\s+nguyên|\s+mình\s+thích)?\s*(?::|là)?\s*([^.!?\n]+)",
        r"\bcách\s+giải thích\s+([^.!?\n]+)",
    )
    for pattern in patterns:
        match = re.search(pattern, sentence, flags=re.IGNORECASE)
        if not match:
            continue
        raw = match.group(1)
        raw = re.split(
            r"\s*(?:\bnhư mình từng\b|\bkhi có thể\b|\bkhi nói về\b|\bhơn là\b)",
            raw,
            maxsplit=1,
            flags=re.IGNORECASE,
        )[0].strip(" .,:;\"'")
        # Filter down to facets that carry concrete style cues or concise directives.
        facets = [f for f in _split_facets(raw) if len(f.split()) <= 8]
        useful = [f for f in facets if any(kw in f.casefold() for kw in _STYLE_KEYWORDS)]
        if useful:
            return ", ".join(useful)
        if raw and len(raw.split()) <= 10:
            return raw

    return None


def _classify_liked_items(raw_list: str) -> tuple[list[str], str | None, str | None]:
    """Split a 'mình thích X, Y và Z' list into interests, drink, and food."""

    interests: list[str] = []
    drink: str | None = None
    food: str | None = None

    for item in _split_facets(raw_list):
        cleaned = _clean_trailing_meta(item)
        if not cleaned or len(cleaned.split()) > 6:
            continue
        low = cleaned.casefold()
        if any(skip in low for skip in ("cách giải thích", "câu trả lời", "style", "trả lời", "tin này", "kiểu", "so sánh giữa", "nhấn")):
            continue
        if any(d in low for d in _DRINK_HINTS):
            drink = cleaned
        elif any(f in low for f in _FOOD_HINTS):
            food = cleaned
        else:
            interests.append(cleaned)

    return interests, drink, food


def _extract_interests_and_tastes(sentence: str) -> tuple[list[str], str | None, str | None]:
    if _has_negation_noise(sentence):
        return [], None, None

    interests: list[str] = []
    drink: str | None = None
    food: str | None = None

    patterns = (
        r"\b(?:đang\s+)?quan tâm(?:\s+nhiều|\s+nhất)?\s+(?:đến|tới)\s+([^.!?\n]+)",
        r"\bđang\s+(?:học\s+thêm|học|tìm hiểu)\s+về\s+([^.!?\n]+)",
        r"(?:\bmình|\bdài hạn:|\bvẫn)\s+(?:vẫn\s+|còn\s+)?thích\s+(?!uống\b|ăn\b|cách\b|câu trả lời\b|kiểu\b)([^.!?\n]+)",
    )
    for pattern in patterns:
        match = re.search(pattern, sentence, flags=re.IGNORECASE)
        if not match:
            continue
        new_interests, maybe_drink, maybe_food = _classify_liked_items(match.group(1))
        for item in new_interests:
            if item.casefold() not in {x.casefold() for x in interests}:
                interests.append(item)
        if maybe_drink:
            drink = maybe_drink
        if maybe_food:
            food = maybe_food

    return interests, drink, food


def extract_profile_updates(message: str) -> dict[str, str]:
    """Convert raw user text into stable profile facts, ignoring questions and noise."""

    updates: dict[str, str] = {}
    for sentence in split_sentences(message):
        if is_question_or_recall(sentence):
            continue

        affirmative = _strip_contrast_tail(sentence)
        if not affirmative:
            continue

        # Sentence-level extraction for multi-item lists and style directives.
        style = _extract_response_style(affirmative)
        if style:
            updates["response_style"] = (
                _merge_field_value("response_style", updates["response_style"], style)
                if "response_style" in updates
                else style
            )

        sent_interests, sent_drink, sent_food = _extract_interests_and_tastes(affirmative)
        if sent_interests:
            joined = ", ".join(sent_interests)
            updates["interests"] = (
                _merge_field_value("interests", updates["interests"], joined)
                if "interests" in updates
                else joined
            )
        if sent_drink:
            updates["favorite_drink"] = sent_drink
        if sent_food:
            updates["favorite_food"] = sent_food

        # Clause-level extraction prevents noise in one clause from polluting another.
        for clause in re.split(r"\s*[;,]|\s+và\s+(?=(?:mình|đang|hiện|làm|ở)\b)", affirmative, flags=re.IGNORECASE):
            clause = normalize_text(clause)
            if not clause or _has_negation_noise(clause):
                continue

            name = _extract_name(clause)
            if name:
                updates["name"] = name

            location = _extract_location(clause)
            if location:
                updates["location"] = location

            profession = _extract_profession(clause)
            if profession:
                updates["profession"] = profession

            drink = _extract_favorite_drink(clause)
            if drink:
                updates["favorite_drink"] = drink

            food = _extract_favorite_food(clause)
            if food:
                updates["favorite_food"] = food

            pet = _extract_pet(clause)
            if pet:
                updates["pet"] = pet

    return {k: v for k, v in updates.items() if v}


def detect_requested_fields(message: str) -> list[str]:
    """Identify which `PROFILE_FIELDS` keys a user recall question is asking about."""

    folded = _fold(message)
    requested: list[str] = []

    field_cues: tuple[tuple[str, tuple[str, ...]], ...] = (
        ("name", ("tên gì", "tên mình", "tên của mình", "tên của bạn", "biết ")),
        ("profession", ("nghề", "công việc", "làm gì", "làm nghề")),
        ("location", ("ở đâu", "nơi ở", "chỗ ở", "nơi sống", "sống ở", "đang ở", "còn ở", "sống tại")),
        ("response_style", ("style", "kiểu trả lời", "cách trả lời", "trả lời như thế nào", "cách giải thích")),
        ("interests", ("quan tâm", "sở thích", "thích gì", "mối quan tâm")),
        ("favorite_drink", ("đồ uống", "thức uống", "uống gì")),
        ("favorite_food", ("món ăn", "ăn gì")),
        ("pet", ("nuôi con", "nuôi gì", "thú cưng", "con gì")),
    )
    for key, cues in field_cues:
        if any(cue in folded for cue in cues):
            requested.append(key)

    if "name" not in requested and re.search(
        r"\btên(?=\s*(?:,|và\b|:|$|\?|\b(?:gì|mình|của\s+mình|của\s+bạn|hiện\s+tại)\b))",
        folded,
    ):
        requested.append("name")

    if "location" not in requested and re.search(r"\b(?:nơi|chỗ)\b[^.?!]*\b(?:sống|ở)\b", folded):
        requested.append("location")

    if not requested and any(cue in folded for cue in ("tóm tắt", "mô tả", "mình là ai")):
        return [key for key in PROFILE_FIELDS]

    # When asking "biết <Name> là ai không" without naming explicit fields, give concise profile overview.
    if requested == ["name"] and ("là ai" in folded or "tóm tắt" in folded):
        for fallback_key in ("profession", "location", "interests"):
            if fallback_key not in requested:
                requested.append(fallback_key)

    return requested


def answer_from_facts(facts: dict[str, str], message: str) -> str | None:
    """Format a deterministic Vietnamese recall answer strictly from stored `facts`."""

    requested = detect_requested_fields(message)
    if not requested:
        return None

    lines: list[str] = []
    missing_labels: list[str] = []
    for key in requested:
        label = PROFILE_FIELDS.get(key, key)
        value = facts.get(key)
        if value:
            lines.append(f"- {label}: {value}")
        else:
            missing_labels.append(label.lower())

    if not lines:
        return None

    style = _fold(facts.get("response_style", ""))
    if "bullet" in style or len(lines) > 2:
        body = "\n".join(lines)
    else:
        body = "; ".join(line[2:] for line in lines) + "."

    if missing_labels and len(lines) < len(requested):
        body += f"\n(Chưa có thông tin về: {', '.join(missing_labels)}.)"
    return body


def _parse_summary_facts(summary_text: str) -> dict[str, str]:
    """Parse pinned `Facts: ...` header produced by `summarize_messages`."""

    label_to_key = {label.casefold(): key for key, label in PROFILE_FIELDS.items()}
    pinned: dict[str, str] = {}
    for line in summary_text.splitlines():
        if not line.startswith("Facts:"):
            continue
        payload = line[len("Facts:") :].strip()
        for segment in payload.split(" | "):
            if ":" not in segment:
                continue
            label, value = segment.split(":", 1)
            key = label_to_key.get(label.strip().casefold())
            val = normalize_text(value)
            if key and val:
                pinned[key] = val
    return pinned


def _shorten_snippet(text: str, limit: int = 85) -> str:
    sentences = split_sentences(text)
    snippet = sentences[0] if sentences else normalize_text(text)
    if len(snippet) <= limit:
        return snippet
    return snippet[: limit - 3].rstrip() + "..."


def summarize_messages(messages: list[dict[str, str]], max_items: int = 6) -> str:
    """Create a bounded two-tier summary preserving pinned facts and recent highlights."""

    pinned_facts: dict[str, str] = {}
    highlights: list[str] = []
    seen_prefixes: set[str] = set()

    for msg in messages:
        role = str(msg.get("role", "user")).strip()
        content = normalize_text(str(msg.get("content", "")))
        if not content:
            continue

        if role == "summary":
            for key, val in _parse_summary_facts(content).items():
                pinned_facts[key] = _merge_field_value(key, pinned_facts.get(key, ""), val)
            for line in content.splitlines():
                if line.startswith("- "):
                    item = line[2:].strip()
                    prefix = item[:36].casefold()
                    if item and prefix not in seen_prefixes:
                        seen_prefixes.add(prefix)
                        highlights.append(item)
            continue

        if role == "user":
            for key, val in extract_profile_updates(content).items():
                pinned_facts[key] = _merge_field_value(key, pinned_facts.get(key, ""), val)

        snippet = f"{role}: {_shorten_snippet(content)}"
        prefix = snippet[:36].casefold()
        if prefix not in seen_prefixes:
            seen_prefixes.add(prefix)
            highlights.append(snippet)

    cap = max(1, int(max_items))
    if len(highlights) > cap:
        if cap == 1:
            highlights = [highlights[-1]]
        else:
            # Keep the earliest milestone and the most recent context highlights.
            highlights = [highlights[0], *highlights[-(cap - 1) :]]

    parts: list[str] = []
    if pinned_facts:
        fact_pairs = [
            f"{PROFILE_FIELDS.get(k, k)}: {v}" for k, v in pinned_facts.items() if v
        ]
        if fact_pairs:
            parts.append("Facts: " + " | ".join(fact_pairs))
    for item in highlights:
        parts.append(f"- {item}")

    return "\n".join(parts)


@dataclass
class CompactMemoryManager:
    """Manage per-thread recent messages and bounded summaries for long conversations."""

    threshold_tokens: int
    keep_messages: int
    state: dict[str, dict[str, object]] = field(default_factory=dict)

    def _ensure_thread(self, thread_id: str) -> dict[str, object]:
        if thread_id not in self.state:
            self.state[thread_id] = {
                "messages": [],
                "summary": "",
                "compactions": 0,
            }
        return self.state[thread_id]

    def append(self, thread_id: str, role: str, content: str) -> None:
        entry = self._ensure_thread(thread_id)
        messages: list[dict[str, str]] = entry["messages"]  # type: ignore[assignment]
        messages.append({"role": role, "content": content})

        summary_text = str(entry["summary"])
        total_tokens = estimate_tokens(summary_text) + sum(
            estimate_tokens(m["content"]) for m in messages
        )

        keep = max(0, int(self.keep_messages))
        if total_tokens > self.threshold_tokens and len(messages) > keep:
            cutoff = len(messages) - keep
            older = messages[:cutoff]
            recent = messages[cutoff:]

            to_summarize: list[dict[str, str]] = []
            if summary_text.strip():
                to_summarize.append({"role": "summary", "content": summary_text})
            to_summarize.extend(older)

            entry["summary"] = summarize_messages(to_summarize)
            entry["messages"] = recent
            entry["compactions"] = int(entry["compactions"]) + 1

    def context(self, thread_id: str) -> dict[str, object]:
        entry = self.state.get(thread_id)
        if not entry:
            return {"messages": [], "summary": "", "compactions": 0}
        return {
            "messages": [dict(m) for m in entry["messages"]],  # type: ignore[index]
            "summary": str(entry["summary"]),
            "compactions": int(entry["compactions"]),
        }

    def compaction_count(self, thread_id: str) -> int:
        entry = self.state.get(thread_id)
        if not entry:
            return 0
        return int(entry["compactions"])
