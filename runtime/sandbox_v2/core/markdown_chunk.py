"""Map Markdown block tokens back to original, unrendered source lines."""
import os
import re
from functools import cache

from .text import ChunkDraft, MAX_CHUNK_CHARS, MIN_CHUNK_CHARS, clean_heading, first_sentence

_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_FENCE = re.compile(r"^\s*(?:\x60{3}|~~~)")


@cache
def _parser():
    from markdown_it import MarkdownIt

    return MarkdownIt("zero").enable(["fence", "heading"])


def _headings(lines):
    """Normalize fence toggles, including mismatched markers and indented PowerShell examples."""
    blocks = []
    for line in lines:
        if _FENCE.match(line):
            blocks.append("~~~")
        elif match := _HEADING.match(line):
            blocks.append(match[1] + " " + match[2])
        else:
            blocks.append(line)
    for token in _parser().parse("\n".join(blocks)):
        if token.type == "heading_open":
            index = token.map[0]
            if match := _HEADING.match(lines[index]):
                yield index, len(token.markup), match[2].strip()


def _pack(parts, separator, limit):
    pending = ""
    for part in parts:
        if pending and len(pending) + len(separator) + len(part) > limit:
            yield pending.strip()
            pending = ""
        pending = (pending + separator + part).strip() if pending else part
    if pending:
        yield pending.strip()


def _pieces(body, limit):
    ordinary = []
    for paragraph in re.split(r"\n\s*\n", body):
        paragraph = paragraph.strip("\n")
        if not paragraph.strip():
            continue
        if len(paragraph) <= limit:
            ordinary.append(paragraph)
            continue
        yield from _pack(ordinary, "\n\n", limit)
        ordinary.clear()
        sentences = re.split(r"(?<=[。！？；!?;])\s*|\n", paragraph)
        yield from _pack((part.strip() for part in sentences if part.strip()), " ", limit)
    yield from _pack(ordinary, "\n\n", limit)


def _sections(text, source_name):
    lines = text.split("\n")
    headings = list(_headings(lines))
    if headings or os.getenv("MEM_NO_SECTION_SPLIT"):
        titles, start = {}, 0
        for index, level, title in [*headings, (len(lines), 0, "")]:
            body = re.sub(r"\n{3,}", "\n\n", "\n".join(lines[start:index])).strip()
            if body:
                yield " > ".join(titles.values()), body, False
            titles = {depth: name for depth, name in titles.items() if depth < level}
            titles[level] = title
            start = index + 1
        return
    sections = [part.strip() for part in re.split(r"(?m)^\s*§\s*$", text) if len(part.strip()) >= MIN_CHUNK_CHARS]
    if len(sections) > 1:
        for part in sections:
            yield first_sentence(part), part, False
    else:
        title = clean_heading(first_sentence(text)) or clean_heading(source_name.rsplit("/", 1)[-1])
        yield title, text, True


def chunk_text(text, *, max_chars=MAX_CHUNK_CHARS, source_name=""):
    drafts = []
    for heading, body, plain in _sections(re.sub(r"\r\n?", "\n", text), source_name):
        pieces = _pieces(body, max_chars) if plain or len(body) > max_chars else [body]
        for piece in pieces:
            if (len(piece) >= MIN_CHUNK_CHARS and re.search(r"[\w\u3400-\u9fff]", piece)
                    and piece.strip("-=*_~ \n\t|")):
                drafts.append(ChunkDraft(heading, piece))
    return drafts
