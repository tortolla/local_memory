from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from app.retrieval.utils import clean_text


SUPPORTED_EXTENSIONS = {".md", ".txt", ".pdf", ".docx", ".json", ".jsonl"}
DEFAULT_CATEGORY = "documents"
DEFAULT_SOURCE_GROUP = "inbox"
MAX_AUTO_KEYWORDS = 10

_WORD_RE = re.compile(r"[A-Za-zА-Яа-яЁё][A-Za-zА-Яа-яЁё-]{3,}")
_HEADING_RE = re.compile(r"^\s*#{1,6}\s+(.+?)\s*#*\s*$", re.MULTILINE)
_STOP_WORDS = {
    "более", "будет", "были", "было", "быть", "ваш", "ведь", "весь", "всего",
    "всех", "где", "далее", "данной", "данный", "для", "документ", "должен",
    "если", "есть", "еще", "когда", "которого", "которой", "которые", "который",
    "между", "может", "настоящего", "настоящий", "него", "однако", "после",
    "при", "также", "такой", "того", "только", "этого", "этой", "этот",
    "shall", "that", "the", "this", "with", "from", "have", "will", "your",
}


@dataclass(frozen=True)
class LoadedDocument:
    path: Path
    text: str
    doc_id: str
    title: str
    category: str
    source_group: str
    section_code: str | None
    section_title: str | None
    key_words: list[str]
    url: str | None
    downloaded_at: str | None


def discover_documents(documents_dir: Path) -> list[Path]:
    if not documents_dir.exists():
        return []

    return sorted(
        path
        for path in documents_dir.rglob("*")
        if path.is_file()
        and path.suffix.lower() in SUPPORTED_EXTENSIONS
        and not path.name.startswith("~$")
        and not path.name.startswith(".")
    )


def _read_text(path: Path) -> str:
    for encoding in ("utf-8", "cp1251"):
        try:
            return path.read_text(encoding=encoding)
        except UnicodeDecodeError:
            pass
    return path.read_text(errors="ignore")


def _read_pdf(path: Path) -> str:
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise RuntimeError(
            "Для PDF установи зависимости: pip install -r requirements.txt"
        ) from exc

    reader = PdfReader(str(path))
    return "\n\n".join(page.extract_text() or "" for page in reader.pages)


def _read_docx(path: Path) -> str:
    try:
        from docx import Document
    except ImportError as exc:
        raise RuntimeError(
            "Для DOCX установи зависимости: pip install -r requirements.txt"
        ) from exc

    document = Document(str(path))
    blocks = [paragraph.text for paragraph in document.paragraphs]
    for table in document.tables:
        for row in table.rows:
            blocks.append(" | ".join(cell.text for cell in row.cells))
    return "\n\n".join(blocks)


def _flatten_message_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return clean_text(value)
    if isinstance(value, (int, float, bool)):
        return str(value)
    if isinstance(value, list):
        parts = [_flatten_message_text(item) for item in value]
        return clean_text("\n".join(part for part in parts if part))
    if isinstance(value, dict):
        for key in ("parts", "text", "content", "message"):
            if key in value:
                text = _flatten_message_text(value[key])
                if text:
                    return text
    return ""


def _message_role(message: dict[str, Any]) -> str:
    author = message.get("author")
    if isinstance(author, dict):
        author = author.get("role") or author.get("name")
    role = message.get("role") or message.get("from") or message.get("sender") or author
    role = clean_text(str(role or "Сообщение"))
    aliases = {
        "user": "Пользователь",
        "assistant": "Ассистент",
        "system": "Система",
        "tool": "Инструмент",
    }
    return aliases.get(role.lower(), role)


def _render_message(message: Any) -> str:
    if isinstance(message, str):
        return clean_text(message)
    if not isinstance(message, dict):
        return ""

    nested = message.get("message")
    if isinstance(nested, dict):
        message = nested

    text = _flatten_message_text(
        message.get("content")
        or message.get("text")
        or message.get("parts")
        or message.get("body")
    )
    if not text:
        return ""

    timestamp = message.get("date") or message.get("created_at") or message.get("create_time")
    prefix = _message_role(message)
    if timestamp:
        prefix = f"{prefix} [{timestamp}]"
    return f"{prefix}: {text}"


def _render_conversation(obj: Any) -> str:
    if isinstance(obj, dict) and isinstance(obj.get("mapping"), dict):
        nodes = []
        for order, node in enumerate(obj["mapping"].values()):
            if not isinstance(node, dict) or not isinstance(node.get("message"), dict):
                continue
            message = node["message"]
            timestamp = message.get("create_time")
            if isinstance(timestamp, (int, float)):
                sort_key = f"0:{float(timestamp):024.6f}"
            elif timestamp is not None:
                sort_key = f"1:{timestamp}"
            else:
                sort_key = f"2:{order:012d}"
            nodes.append((sort_key, order, message))
        rendered = [_render_message(item[2]) for item in sorted(nodes)]
        return "\n\n".join(item for item in rendered if item)

    if isinstance(obj, dict):
        for key in ("messages", "conversation", "history", "items"):
            if isinstance(obj.get(key), list):
                rendered = [_render_message(item) for item in obj[key]]
                text = "\n\n".join(item for item in rendered if item)
                if text:
                    return text

        rendered = _render_message(obj)
        if rendered:
            return rendered

    if isinstance(obj, list):
        rendered = [_render_message(item) for item in obj]
        text = "\n\n".join(item for item in rendered if item)
        if text:
            return text

    return clean_text(json.dumps(obj, ensure_ascii=False, indent=2))


def _read_json(path: Path) -> str:
    raw = _read_text(path)
    if path.suffix.lower() == ".jsonl":
        records = []
        for line_number, line in enumerate(raw.splitlines(), start=1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"некорректный JSONL в строке {line_number}: {exc.msg}"
                ) from exc
        return _render_conversation(records)

    try:
        return _render_conversation(json.loads(raw))
    except json.JSONDecodeError as exc:
        raise ValueError(f"некорректный JSON: {exc.msg}") from exc


def read_document(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix in {".md", ".txt"}:
        return clean_text(_read_text(path))
    if suffix in {".json", ".jsonl"}:
        return clean_text(_read_json(path))
    if suffix == ".pdf":
        return clean_text(_read_pdf(path))
    if suffix == ".docx":
        return clean_text(_read_docx(path))
    raise ValueError(f"Неподдерживаемый формат: {path}")


def _parse_front_matter(text: str) -> tuple[dict[str, Any], str]:
    if not text.startswith("---\n"):
        return {}, text

    end = text.find("\n---", 4)
    if end < 0:
        return {}, text

    try:
        metadata = yaml.safe_load(text[4:end]) or {}
    except yaml.YAMLError:
        return {}, text

    if not isinstance(metadata, dict):
        return {}, text

    body = text[end + 4 :].lstrip("\n")
    return metadata, body


def _humanize_name(value: str) -> str:
    value = re.sub(r"[_-]+", " ", value)
    value = re.sub(r"\s+", " ", value).strip()
    return value or "Без названия"


def _slug(value: str) -> str:
    value = value.lower().replace("ё", "е")
    value = re.sub(r"[^0-9a-zа-я]+", "-", value).strip("-")
    return value[:60] or "document"


def _first_title(text: str, fallback: str) -> str:
    heading = _HEADING_RE.search(text)
    if heading:
        return clean_text(heading.group(1))[:300]

    for line in text.splitlines():
        line = clean_text(line)
        if 3 <= len(line) <= 300:
            return line
    return _humanize_name(fallback)


def _auto_keywords(text: str, limit: int = MAX_AUTO_KEYWORDS) -> list[str]:
    counts: dict[str, int] = {}
    display: dict[str, str] = {}

    for match in _WORD_RE.finditer(text):
        original = match.group(0).strip("-")
        normalized = original.lower().replace("ё", "е")
        if normalized in _STOP_WORDS or len(normalized) < 4:
            continue
        counts[normalized] = counts.get(normalized, 0) + 1
        display.setdefault(normalized, original.lower())

    ranked = sorted(counts, key=lambda word: (-counts[word], word))
    return [display[word] for word in ranked[:limit] if counts[word] >= 2]


def _string_list(value: Any) -> list[str]:
    if isinstance(value, str):
        value = [part.strip() for part in value.split(",")]
    if not isinstance(value, list):
        return []
    return [str(item).strip() for item in value if str(item).strip()]


def load_document(path: Path, documents_dir: Path) -> LoadedDocument:
    raw_text = read_document(path)
    metadata, text = _parse_front_matter(raw_text) if path.suffix.lower() == ".md" else ({}, raw_text)
    text = clean_text(text)
    if not text:
        raise ValueError("документ не содержит извлекаемого текста")

    relative = path.relative_to(documents_dir)
    parent_parts = relative.parent.parts
    category = str(metadata.get("category") or (parent_parts[0] if parent_parts else DEFAULT_CATEGORY))
    source_group = str(
        metadata.get("source_group")
        or (parent_parts[-1] if parent_parts else DEFAULT_SOURCE_GROUP)
    )
    title = str(metadata.get("title") or _first_title(text, path.stem)).strip()

    path_hash = hashlib.sha1(relative.as_posix().encode("utf-8")).hexdigest()[:10]
    doc_id = str(metadata.get("doc_id") or f"{_slug(path.stem)}-{path_hash}")
    key_words = _string_list(metadata.get("key_words") or metadata.get("keywords"))
    if not key_words:
        key_words = _auto_keywords(text)

    return LoadedDocument(
        path=path,
        text=text,
        doc_id=doc_id,
        title=title,
        category=category,
        source_group=source_group,
        section_code=_optional_string(metadata.get("section_code")),
        section_title=_optional_string(metadata.get("section_title")),
        key_words=key_words,
        url=_optional_string(metadata.get("url")),
        downloaded_at=_optional_string(metadata.get("downloaded_at")),
    )


def _optional_string(value: Any) -> str | None:
    if value is None:
        return None
    value = str(value).strip()
    return value or None
