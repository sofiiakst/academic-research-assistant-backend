import re

_REF_HEADING = re.compile(
    r"^(references|bibliography|literature\s+cited|works\s+cited|reference\s+list)$", re.I
)
_STRIP_NUM = re.compile(r"^\s*(?:\d+(?:\.\d+)*\.?|[IVX]+\.|[A-Z]\.)\s+")

# symbols that show up in formulas but almost never in ordinary sentences
_MATH_SYMBOLS = set("=≈≠≤≥∑∏∫∂∇∈∉⊂⊆∪∩→⇒∞±×·√ΔΩθλσμαβγδεφψωΣΠ∥‖")
_EQ_NUMBER = re.compile(r"\(\s*\d{1,2}(\.\d+)?\s*\)\s*$")          # "... (3)" at the end of a line
_LONG_WORD = re.compile(r"[A-Za-z]{5,}")


def _looks_like_math(line: str) -> bool:
    s = line.strip()
    if not s or len(s) > 220:
        return False
    symbols = sum(ch in _MATH_SYMBOLS for ch in s)
    if symbols == 0 and not _EQ_NUMBER.search(s):
        return False
    # prose has many long words; formula lines have few
    return len(_LONG_WORD.findall(s)) <= 3


def extract_math_text(text: str, max_chars: int = 6000) -> str:
    """Collect formula-looking lines from the whole paper (references excluded), each with one line of
    context on both sides, so equations are found even when they sit outside a 'Methods' section."""
    lines = text.split("\n")
    cut = len(lines)
    for i in range(len(lines) // 2, len(lines)):
        if _REF_HEADING.match(_STRIP_NUM.sub("", lines[i].strip())):
            cut = i
            break
    body = lines[:cut]

    keep: set[int] = set()
    for i, line in enumerate(body):
        if _looks_like_math(line):
            keep.update(j for j in (i - 1, i, i + 1) if 0 <= j < len(body))

    out, prev = [], -2
    for i in sorted(keep):
        if i != prev + 1:
            out.append("---")                       # gap between separate formulas
        out.append(body[i].strip())
        prev = i
    if out and out[0] == "---":
        out.pop(0)
    return "\n".join(out)[:max_chars]