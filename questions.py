"""Finding the questions a reply asks, by parsing its Markdown. No model call.

A question is a sentence that ends in "?". Questions in code, quotes, headings and tables
aren't asked of the user, so they don't count. One that the reply goes on to answer itself
does: telling those apart would take a model.
"""
import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Question:
    text: str    # Markdown source, on one line
    start: int   # offsets into the reply, as Python counts them
    end: int


_LIST_ITEM = re.compile(r"\s*(?:[-*+]|\d+[.)])\s+(?:\[[ xX]\]\s+)?")
_FENCE = re.compile(r"\s*(?:(?:[-*+]|\d+[.)])\s+)?(`{3,}|~{3,})")
_SKIPPED = re.compile(r"\s*(?:>|\||#{1,6}\s)")   # quote, table, heading
# Where a "?" isn't punctuation: inline code, a link's address, a bare address.
_HIDDEN = re.compile(r"(?<!`)(`+)(?!`).+?(?<!`)\1(?!`)"
                     r"|\]\([^)\s]*\)"
                     r"|https?://\S+?(?=[?.!,;:)*_\"'>]*(?:\s|$))", re.S)
# The end of a sentence. Before a lower-case word it isn't one: 'he asked "why?" and left'.
_STOP = re.compile(r"(?<!\be\.g)(?<!\bi\.e)(?<!\bvs)[.!?…]+[)\]*_~\"'”’]*(?=\s+[^a-z\s]|\s*$)")


def _blocks(content: str) -> list[tuple[int, int]]:
    """The (start, end) of each paragraph and list item that could ask something."""
    blocks: list[tuple[int, int]] = []
    fence = ""       # the open code fence's marker
    joins = False    # the next line may carry on the last block
    at = 0
    for line in content.splitlines(keepends=True):
        start, at = at, at + len(line)
        marker = _FENCE.match(line)
        if fence:
            if marker and marker[1].startswith(fence) and not line[marker.end():].strip():
                fence = ""
            continue
        if marker:
            fence, joins = marker[1], False
            continue
        if not line.strip() or _SKIPPED.match(line):
            joins = False
            continue
        item = _LIST_ITEM.match(line)
        if item or not joins:
            blocks.append((start + (item.end() if item else 0), at))
        else:
            blocks[-1] = (blocks[-1][0], at)
        joins = True
    return blocks


def find(content: str) -> list[Question]:
    found = []
    for start, end in _blocks(content):
        block = _HIDDEN.sub(lambda m: "x" * len(m[0]), content[start:end])
        begin = 0
        for stop in _STOP.finditer(block):
            begin += len(block[begin:]) - len(block[begin:].lstrip())
            if "?" in stop[0]:
                a, b = start + begin, start + stop.end()
                found.append(Question(" ".join(content[a:b].split()), a, b))
            begin = stop.end()
    return found
