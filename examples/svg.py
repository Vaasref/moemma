"""Extract a complete SVG even when the response has malformed fences."""
import re

_FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})([^\n]*)$", re.MULTILINE)
_SVG_TAG = re.compile(
    r"""<!--.*?-->|<!\[CDATA\[.*?\]\]>|</svg\s*>|<svg(?=[\s/>])(?:[^<>"']|"[^"]*"|'[^']*')*>""",
    re.IGNORECASE | re.DOTALL,
)


def _markdown_sections(text):
    """Yield separate prose and fenced sections so tags cannot span code blocks."""
    opener = None
    start = 0
    language = None
    for match in _FENCE.finditer(text):
        marker, info = match.groups()
        if opener is None:
            yield None, text[start:match.start()]
            opener = marker
            fields = info.split()
            language = fields[0].lower() if fields else ""
        elif not marker.startswith(opener) or info.strip():
            continue
        else:
            yield language, text[start:match.start()]
            opener = language = None
        start = match.end()
    # A complete SVG may still be usable if generation stopped before the fence.
    yield language, text[start:]


def _svg_documents(text):
    depth = 0
    for match in _SVG_TAG.finditer(text):
        tag = match.group()
        if tag.startswith("<!"):
            continue
        if tag.startswith("</"):
            if not depth:
                continue
            depth -= 1
        else:
            if not depth:
                start = match.start()
            if not tag.endswith("/>"):
                depth += 1
        if not depth:
            yield text[start:match.end()]


def extract_svg(s: str, begin: str = "<svg", end: str = "</svg>") -> str | None:
    if (begin, end) != ("<svg", "</svg>"):
        pattern = re.escape(begin) + ".*?" + re.escape(end)
        return max(re.findall(pattern, s, re.DOTALL), key=len, default=None)

    best = None
    best_score = (0, 0)
    for language, section in _markdown_sections(s):
        priority = 2 if language == "svg" else int(language is not None)
        for drawing in _svg_documents(section):
            score = (priority, len(drawing))
            if score > best_score:
                best = drawing
                best_score = score
    return best
