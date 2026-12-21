"""Keep provider framing out of visible replies, even across text deltas."""

import re

_ANSWER = ("antml:answer\n", "antml:answer\r\n", "antml:answer>", "<antml:answer>")
_THINKING = (
    "antml:thinking_mode\n", "antml:thinking_mode\r\n", "antml:thinking_mode>",
    "<antml:thinking_mode>", "<thinking_mode>",
)
_END_THINKING = re.compile(r"</(?:antml:)?thinking_mode>")
_END_ANSWER = ("</antml:answer>", "</answer>")


class AnswerFraming:
    """One response. Recognize standalone control lines, leaving prose intact."""

    def __init__(self) -> None:
        self._pending = ""
        self._private = False
        self._line_start = True
        self._started = False
        self._after_tag = False
        self._framed = False
        self._done = False

    def feed(self, delta: str, *, relay_blanks: bool = False) -> str:
        # A native blank frame is observable before the first word. It cannot
        # resolve a partial marker or mark the reply as started.
        if relay_blanks and not self._started and not self._framed and not self._pending and delta.isspace():
            return delta
        text, self._pending = self._pending + delta, ""
        visible: list[str] = []
        while text and not self._done:
            if self._private:
                end = _END_THINKING.search(text)
                if end is None:
                    # Only the possible start of a split closing tag can be useful.
                    self._pending = text[-len("</antml:thinking_mode>"):]
                    break
                text = text[end.end():]
                self._private = False
            if self._line_start:
                prefix = text.lstrip(" \t") if self._started and not self._after_tag else text.lstrip()
                marker = next((m for m in _THINKING + _ANSWER if prefix.startswith(m)), None)
                if marker:
                    self._private = marker in _THINKING
                    self._after_tag = self._framed = True
                    text = prefix[len(marker):]
                    continue
                if any(m.startswith(prefix) for m in _THINKING + _ANSWER):
                    self._pending = text
                    break
                if self._after_tag:
                    text = prefix
                    self._after_tag = False
            line, newline, text = text.partition("\n")
            if self._framed and "<" in line:
                for tag in _END_ANSWER:
                    if tag in line:
                        line = line.partition(tag)[0]
                        self._done = True
                if not self._done and not newline:
                    tail = line[line.rfind("<"):]
                    if any(tag.startswith(tail) for tag in _END_ANSWER):
                        line, self._pending = line[:-len(tail)], tail
            self._started = True
            visible.append(line)
            self._line_start = bool(newline)
            if newline and not self._done:
                visible.append(newline)
        return "".join(visible)

    def finish(self) -> str:
        text, self._pending = self._pending, ""
        self._line_start = self._framed = False
        if self._private or self._done or text.strip() in ("antml:answer", "antml:thinking_mode"):
            return ""
        return text.lstrip() if self._after_tag else text


def answer_body(text: str) -> str:
    if "antml:" not in text and "thinking_mode" not in text:
        return text
    framing = AnswerFraming()
    return framing.feed(text) + framing.finish()
