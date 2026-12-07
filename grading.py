"""Load the evaluation questions and grade a final answer against its reference.

Multiple-choice answers are reduced to an option letter. Numeric answers must be a bare number or end with a
line such as "Answer: 42" and are compared as decimals. Short answers are compared with the reference and its
aliases after lower-casing and removing ASCII punctuation, English articles and extra whitespace.
"""
import json
import re
import string
from decimal import Decimal

from design import ROOT

QUESTIONS = ROOT / "data/collab-graphs"
QUESTION_FILES = {"dev": "dev-questions.json", "main": "transfer-questions.json"}


def load_questions(split):
    """The 56 development ("dev") or 448 transfer ("main") questions with their reference answers."""
    return json.loads((QUESTIONS / QUESTION_FILES[split]).read_text())


# "Answer: X", "Final answer = X", "the answer is (X)", "The correct answer is: X" (not "to answer this, ...").
_ANSWER_LINE = re.compile(r"\banswer\b\**\s*(?:is\b\s*:?|:|=)\s*\**\s*(.+)", re.IGNORECASE)
# Format placeholders a model may echo: "Answer: $LETTER", "The answer is (X)".
_PLACEHOLDERS = {"x", "n", "<x>", "<n>", "<answer>", "<number>", "<letter>", "...", "letter",
                 "answer", "number", "your answer", "final answer"}
# A quoted template: 'Answer: $LETTER' (without quotes), "The answer is (X)" at the end.
_QUOTED_PLACEHOLDER = re.compile(r"^[\s*(\[<$]*(?:X|N|[Ll]etter|LETTER|[Aa]nswer|ANSWER)[)\]>$]*\s*[\"'\u201d]")
# Markdown emphasis closing the answer: "**Answer: 42**", "*Answer: B*.".
_TRAILING_EMPHASIS = re.compile(r"\s*(\*+|_{2,})\s*\.?\s*$")
# An option label opening the answer: "B", "(B)", "B)", "B.", "B: text".
_LABEL_START = re.compile(r"^\(([A-J])\)(?=[\s.,:;]|$)|^([A-J])(?=[.):,;]|$)")
_LABEL_PAREN = re.compile(r"(?<![\w\\])\(([A-J])\)")


def _answer_lines(text):
    """(position, rest of line) of every 'Answer: ...' that is not a placeholder."""
    out = []
    for m in _ANSWER_LINE.finditer(text):
        rest = m.group(1).strip()
        if rest.strip(".*()$'\" ").lower() not in _PLACEHOLDERS and \
                not _QUOTED_PLACEHOLDER.match(rest):
            out.append((m.start(), _TRAILING_EMPHASIS.sub("", rest)))
    return out


def _boxes(text):
    """(position, content) of every non-empty \\boxed{...} or \\fbox{...}."""
    out = []
    for m in re.finditer(r"\\(?:boxed|fbox)\s*\{", text):
        depth, j = 0, m.end() - 1
        while j < len(text):
            depth += {"{": 1, "}": -1}.get(text[j], 0)
            if depth == 0:
                break
            j += 1
        content = text[m.end():j].strip()
        if depth == 0 and content:
            out.append((m.start(), content))
    return out


def boxed(text):
    """Content of the last \\boxed{...} or \\fbox{...} (balanced braces)."""
    found = _boxes(text)
    return found[-1][1] if found else None


def final_part(text):
    """The final answer as written: the later of the last 'Answer: ...' part and the last \\boxed{}."""
    lines, boxes = _answer_lines(text), _boxes(text)
    if lines and (not boxes or lines[-1][0] > boxes[-1][0]):
        part = lines[-1][1]
        return boxed(part) or part
    return boxes[-1][1] if boxes else None


def _clean(part):
    """The answer part without LaTeX delimiters, \\text{} wrappers, spacing, emphasis and closing punctuation."""
    s = boxed(part) or part
    s = re.sub(r"\\(?:text|textbf|mathrm|mathbf|mbox)\s*\{([^{}]*)\}", r"\1", s)
    s = s.replace("{,}", ",")
    s = re.sub(r"\\[(\[)\]]|\$|\\left\b|\\right\b|\\displaystyle\b|\\[!,;: ]", "", s)
    s = re.sub(r"\\[dt]frac\b", r"\\frac", s)
    s = re.sub(r"\^\s*\{?\\circ\}?|\\%", "", s)
    return s.strip().strip("*_").strip().rstrip(".").strip()


def _label(part, labels="ABCDEFGHIJ"):
    """The option label an answer part names, when it is written as one."""
    s = _clean(part)
    for m in (_LABEL_START.match(s), *_LABEL_PAREN.finditer(s)):
        if m and (m.group(1) or m.group(2)) in labels:
            return m.group(1) or m.group(2)
    return None


def _pronoun(s, i):
    """Whether the capital letter at s[i] reads as a word ("I think", "A careful reading")."""
    return s[i] in "AI" and bool(re.match(r"\s+[a-z]|'", s[i + 1:]))


def extract_choice(text, labels="ABCDEFGHIJ"):
    """The option letter of the final answer, or None.

    Reads the final answer part ("The answer is (B)", "Answer: B", "**Answer: B**", \\boxed{B}): an option label
    opening it, a parenthesized label, a lower-case one, else a capital letter standing alone that is not a pronoun
    or article. Without a final part: the last bare label such as "(B)" or "B." near the end.
    """
    lab = re.escape(labels)
    part = final_part(text)
    if part:
        found = _label(part, labels)
        if found:
            return found
        s = _clean(part)
        m = re.match(rf"^\W*([{lab.lower()}])(?=[\s.):,;]|$)", s)  # "Answer: b"
        if m:
            return m.group(1).upper()
        alone = [(m.group(1), _pronoun(s, m.start())) for m in re.finditer(rf"\b([{lab}])\b", s)]
        best = [c for c, word in alone if not word] or [c for c, _ in alone]
        if best:
            return best[0]
    letters = re.findall(rf"(?:^|[\s(])([{lab}])(?:[).:]|$)", text[-200:], re.MULTILINE)
    return letters[-1] if letters else None


def choice_letter(answer):
    """A single option letter, or the letter extracted from a longer reply."""
    stripped = answer.strip()
    if len(stripped) == 1 and stripped.upper() in "ABCDEFGHIJ":
        return stripped.upper()
    return extract_choice(stripped)


def grade(item, response):
    """(parsed answer, whether it is correct) for one question and one final reply."""
    kind = item.get("grader", "choice")
    if kind == "choice":
        value = choice_letter(response)
        return value, value == item["answer"]
    marked = re.findall(r"^[ \t]*(?:final[ \t]+)?answer[ \t]*:[ \t]*([^\n]+)", response, re.I | re.M)
    value = (marked[-1] if marked else response).strip()
    if kind == "number":
        if not re.fullmatch(r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?", value):
            return None, False
        return value, Decimal(value.replace(",", "")) == Decimal(item["answer"].replace(",", ""))

    def normalize(text):
        text = text.lower().translate(str.maketrans("", "", string.punctuation))
        return " ".join(re.sub(r"\b(a|an|the)\b", " ", text).split())

    targets = {normalize(alias) for alias in [item["answer"], *item["aliases"]]}
    return value or None, bool(normalize(value)) and normalize(value) in targets
