"""Short plain-text titles from Markdown: a chat's title, and the names of threads and notes."""
import re

TITLE_MAX = 80
_LINE_MARKERS = re.compile(r"^\s*(?:#{1,6}\s+|(?:>\s*)+|(?:[-*+]|\d+[.)])\s+(?:\[[ xX]\]\s+)?)")
_INLINE = [
    (re.compile(r"!?\[([^\]]*)\]\([^)]*\)"), r"\1"),                        # links, images → text
    (re.compile(r"<(https?://[^>\s]+)>"), r"\1"),                           # autolinks
    (re.compile(r"`+([^`]*)`+"), r"\1"),                                    # inline code
    (re.compile(r"(\*\*|__|~~)(?=\S)(.+?)(?<=\S)\1"), r"\2"),               # strong, strikethrough
    (re.compile(r"(?<![\w*])([*_])(?=\S)(.+?)(?<=\S)\1(?![\w*])"), r"\2"),  # emphasis
    (re.compile(r"\*\*|__|~~|`"), ""),                                      # unpaired leftovers
]
_ESCAPABLE = "\\`*_{}[]()#+-.!>~|"
_ESCAPE = re.compile(r"\\([" + re.escape(_ESCAPABLE) + r"])")
_HELD = 0xE000   # private-use code points hold escaped characters out of the inline passes


def _plain(line: str) -> str:
    """One Markdown line as plain text: block markers and inline syntax removed."""
    if re.match(r"^\s*(?:```|~~~|(?:[-*_]\s*){3,}$)", line):
        return ""   # code fence or thematic break: no text of its own
    text = _LINE_MARKERS.sub("", line, count=1)
    text = _ESCAPE.sub(lambda m: chr(_HELD + _ESCAPABLE.index(m[1])), text)
    for pattern, repl in _INLINE:
        text = pattern.sub(repl, text)
    text = "".join(_ESCAPABLE[ord(c) - _HELD] if _HELD <= ord(c) < _HELD + len(_ESCAPABLE) else c
                   for c in text)
    return " ".join(text.split())


def title_from(content: str, limit: int = TITLE_MAX) -> str:
    """The first non-empty line as plain text, cut on a word boundary (docs/api.md)."""
    text = next((t for t in map(_plain, content.splitlines()) if t), "")
    if len(text) <= limit:
        return text
    cut = text[:limit - 1]   # room for the ellipsis
    if not text[limit - 1].isspace() and " " in cut:
        cut = cut[:cut.rindex(" ")]   # drop the partial word
    return cut.rstrip(" ,;:-") + "…"
