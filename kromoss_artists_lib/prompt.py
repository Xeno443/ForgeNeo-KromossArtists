"""Find ``@artist`` tags in a prompt and take them out of the text."""

import re
from dataclasses import dataclass, field

# "@" inside a word (mail addresses etc.) is not an artist tag
_AT = re.compile(r"(?<![\w@])@(?=\S)")
_WEIGHT = re.compile(r"\s*:\s*(\d+\.?\d*|\.\d+)\s*\)")
# the name goes on after this point, so a shorter match would be a different artist
_CONTINUES = re.compile(r"[\w'\-]|\s*\\?\(")


@dataclass
class Parsed:
    text: str
    artists: list[tuple[int, float]] = field(default_factory=list)
    unknown: list[str] = field(default_factory=list)


def _match_name(text: str, at: int, table) -> tuple[int, int] | None:
    """Longest known name following the ``@`` at position ``at`` -> (artist index, end position)."""
    # names never contain commas; allow some room for escapes and repeated spaces
    limit = min(len(text), at + 1 + table.max_key + 16)
    for stop in ",\n":
        if (pos := text.find(stop, at, limit)) != -1:
            limit = pos

    for end in range(limit, at + 1, -1):
        if text[end - 1].isspace() or _CONTINUES.match(text, end):
            continue
        # a few names start with "@" themselves
        for start in (at + 1, at):
            if (index := table.find(text[start:end])) is not None:
                return index, end
    return None


def _cut(text: str, start: int, end: int) -> tuple[str, int]:
    """Remove a span together with the comma that separated it -> (text, position to continue from)."""
    before, after = text[:start], text[end:]
    head, tail = before.rstrip(" \t"), after.lstrip(" \t")
    if tail.startswith(",") and (not head or head[-1] in ",\n[(|:"):
        after = tail[1:].lstrip(" \t")
    elif head.endswith(",") and (not tail or tail[0] in "\n])|:"):
        before = head[:-1]
    elif before[-1:] in (" ", "\t") and after[:1] in (" ", "\t"):
        after = tail
    return before + after, len(before)


def parse(text: str, table) -> Parsed:
    out = Parsed(text)
    pos = 0
    while m := _AT.search(out.text, pos):
        start = m.start()
        found = _match_name(out.text, start, table)
        if found is None:
            out.unknown.append(re.split(r"[,\n]", out.text[start:], maxsplit=1)[0].strip()[:60])
            pos = start + 1
            continue

        index, end = found
        weight = 1.0
        # "(@name:1.2)" - without the opening bracket, ":1.2" is ordinary text
        opening = re.search(r"\(\s*$", out.text[:start])
        if opening and (w := _WEIGHT.match(out.text, end)):
            start, end, weight = opening.start(), w.end(), float(w.group(1))
        elif opening and (closing := re.compile(r"\s*\)").match(out.text, end)):
            start, end = opening.start(), closing.end()

        if weight > 0 and all(index != i for i, _ in out.artists):
            out.artists.append((index, weight))
        out.text, pos = _cut(out.text, start, end)
    return out
