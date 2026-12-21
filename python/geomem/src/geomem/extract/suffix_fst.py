# Purpose: Linear-time O(n) Suffix Automaton (SAM / Substring FST) over UTF-8 episode
#          bytes for deterministic verbatim-quote -> ByteSpan anchoring and bounded GBNF
#          substring grammar export for local llama.cpp / vLLM constrained decoding.
# Architectural layer: python/geomem (geomem.extract).
# Created: 2026-12-08.

"""Linear-time Suffix Automaton (Substring FST) over UTF-8 episode bytes.

Transduces verbatim LLM quotes back to exact half-open UTF-8 byte offsets
`ByteSpan(start, end)` in the original episode bytes:

1. Exact UTF-8 substring matching runs in O(|quote| + occurrences) time over a
   Suffix Automaton built in O(n) time and at most 2n - 1 states (for n >= 2).
2. Deterministic whitespace-collapsed fallback aligns quotes with normalized
   whitespace strictly back to the original UTF-8 byte offsets `[start, end)`.
3. `export_gbnf_substring_rule(...)` emits a bounded GBNF grammar production
   for local `llama.cpp` / `vLLM` constrained decoding.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True, order=True)
class ByteSpan:
    """Half-open UTF-8 byte span `[start, end)` inside the episode text."""

    start: int
    end: int


@dataclass
class _SamState:
    """Single state in the Suffix Automaton."""

    transitions: dict[int, int]
    link: int
    length: int
    first_pos: int
    is_clone: bool


_GBNF_RULE_NAME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_-]*$")
_CLAUSE_SPLIT_RE = re.compile(r"[\n.!?;:]+")


def _escape_gbnf_literal(text: str) -> str:
    """Escape a UTF-8 string as a double-quoted GBNF string literal."""
    out: list[str] = []
    for ch in text:
        if ch == "\\":
            out.append("\\\\")
        elif ch == '"':
            out.append('\\"')
        elif ch == "\n":
            out.append("\\n")
        elif ch == "\r":
            out.append("\\r")
        elif ch == "\t":
            out.append("\\t")
        elif ord(ch) < 0x20:
            out.append(f"\\x{ord(ch):02x}")
        else:
            out.append(ch)
    return "".join(out)


def _collapse_whitespace_with_byte_map(
    text: str,
) -> tuple[str, list[int], list[int]]:
    """Collapse Unicode whitespace runs to single ASCII spaces while recording
    the exact original UTF-8 byte start and end offset for every byte of the
    collapsed UTF-8 representation."""
    norm_chars: list[str] = []
    byte_orig_start: list[int] = []
    byte_orig_end: list[int] = []

    orig_byte = 0
    pending_ws_start: Optional[int] = None
    pending_ws_end: int = 0

    for ch in text:
        ch_bytes = ch.encode("utf-8")
        ch_len = len(ch_bytes)
        ch_start = orig_byte
        ch_end = orig_byte + ch_len
        orig_byte = ch_end

        if ch.isspace():
            if norm_chars:
                if pending_ws_start is None:
                    pending_ws_start = ch_start
                pending_ws_end = ch_end
            continue

        if pending_ws_start is not None:
            norm_chars.append(" ")
            byte_orig_start.append(pending_ws_start)
            byte_orig_end.append(pending_ws_end)
            pending_ws_start = None

        norm_chars.append(ch)
        for _ in range(ch_len):
            byte_orig_start.append(ch_start)
            byte_orig_end.append(ch_end)

    return "".join(norm_chars), byte_orig_start, byte_orig_end


class SuffixAutomaton:
    """Linear-time O(n) Suffix Automaton (Substring FST) over UTF-8 bytes."""

    def __init__(
        self,
        text: str,
        *,
        _enable_norm_fallback: bool = True,
    ) -> None:
        self._text: str = text
        self._raw_bytes: bytes = text.encode("utf-8")
        self._states: list[_SamState] = [
            _SamState(transitions={}, link=-1, length=0, first_pos=-1, is_clone=False)
        ]
        self._last: int = 0
        self._enable_norm_fallback: bool = _enable_norm_fallback
        self._norm_sam: Optional[SuffixAutomaton] = None
        self._norm_byte_orig_start: list[int] = []
        self._norm_byte_orig_end: list[int] = []

        for idx, byte_val in enumerate(self._raw_bytes):
            self._extend(byte_val, idx)

        # Build suffix-link tree children once in O(|Q|) for fast occurrence enumeration.
        children: list[list[int]] = [[] for _ in range(len(self._states))]
        for sid in range(1, len(self._states)):
            parent = self._states[sid].link
            if parent >= 0:
                children[parent].append(sid)
        self._link_children: list[list[int]] = children

    @classmethod
    def from_text(cls, text: str) -> SuffixAutomaton:
        """Build a Suffix Automaton over the UTF-8 encoding of `text` in O(n) time."""
        return cls(text)

    @property
    def text(self) -> str:
        return self._text

    @property
    def raw_bytes(self) -> bytes:
        return self._raw_bytes

    @property
    def num_states(self) -> int:
        return len(self._states)

    def _extend(self, byte_val: int, byte_pos: int) -> None:
        cur = len(self._states)
        self._states.append(
            _SamState(
                transitions={},
                link=0,
                length=self._states[self._last].length + 1,
                first_pos=byte_pos,
                is_clone=False,
            )
        )

        p = self._last
        while p != -1 and byte_val not in self._states[p].transitions:
            self._states[p].transitions[byte_val] = cur
            p = self._states[p].link

        if p == -1:
            self._states[cur].link = 0
        else:
            q = self._states[p].transitions[byte_val]
            if self._states[p].length + 1 == self._states[q].length:
                self._states[cur].link = q
            else:
                clone = len(self._states)
                self._states.append(
                    _SamState(
                        transitions=dict(self._states[q].transitions),
                        link=self._states[q].link,
                        length=self._states[p].length + 1,
                        first_pos=self._states[q].first_pos,
                        is_clone=True,
                    )
                )
                while p != -1 and self._states[p].transitions.get(byte_val) == q:
                    self._states[p].transitions[byte_val] = clone
                    p = self._states[p].link
                self._states[q].link = clone
                self._states[cur].link = clone

        self._last = cur

    def _walk(self, needle_bytes: bytes) -> Optional[int]:
        state = 0
        states = self._states
        for b in needle_bytes:
            nxt = states[state].transitions.get(b)
            if nxt is None:
                return None
            state = nxt
        return state

    def contains(self, substr: str) -> bool:
        """Return True iff `substr` occurs verbatim as a UTF-8 byte substring."""
        if not substr:
            return True
        return self._walk(substr.encode("utf-8")) is not None

    def find_all_byte_spans(self, substr: str) -> list[ByteSpan]:
        """Return all exact UTF-8 half-open `ByteSpan(start, end)` occurrences of `substr`,
        sorted deterministically by `(start, end)` ascending."""
        if not substr:
            return []
        needle = substr.encode("utf-8")
        needle_len = len(needle)
        state = self._walk(needle)
        if state is None:
            return []

        end_positions: list[int] = []
        stack: list[int] = [state]
        states = self._states
        children = self._link_children
        while stack:
            sid = stack.pop()
            st = states[sid]
            if not st.is_clone and st.first_pos >= 0:
                end_positions.append(st.first_pos + 1)
            stack.extend(children[sid])

        end_positions.sort()
        return [ByteSpan(start=end - needle_len, end=end) for end in end_positions]

    def _ensure_norm_index(self) -> None:
        if self._norm_sam is not None:
            return
        norm_text, orig_starts, orig_ends = _collapse_whitespace_with_byte_map(self._text)
        self._norm_byte_orig_start = orig_starts
        self._norm_byte_orig_end = orig_ends
        self._norm_sam = SuffixAutomaton(norm_text, _enable_norm_fallback=False)

    def resolve_byte_span(self, quote: str, occurrence: int = 1) -> Optional[ByteSpan]:
        """Resolve `quote` (1-based `occurrence`) to an exact original UTF-8 `ByteSpan`.

        Resolution order:
          1. Exact UTF-8 substring match via the primary Suffix Automaton.
          2. Exact UTF-8 substring match on `quote.strip()` (if leading/trailing whitespace differs).
          3. Deterministic whitespace-collapsed SAM alignment mapped strictly back to exact
             original UTF-8 byte offsets `[start, end)`.

        Returns `None` if `quote` cannot be anchored inside the episode bytes.
        """
        if occurrence < 1 or not quote or not quote.strip():
            return None

        # 1. Exact UTF-8 substring match via SAM
        exact = self.find_all_byte_spans(quote)
        if len(exact) >= occurrence:
            return exact[occurrence - 1]

        # 2. Exact match on stripped quote when quote has extra surrounding whitespace
        stripped = quote.strip()
        if stripped != quote:
            exact_stripped = self.find_all_byte_spans(stripped)
            if len(exact_stripped) >= occurrence:
                return exact_stripped[occurrence - 1]

        # 3. Deterministic whitespace-collapsed alignment strictly back to original byte offsets
        if not self._enable_norm_fallback:
            return None
        norm_quote = " ".join(stripped.split())
        if not norm_quote:
            return None

        self._ensure_norm_index()
        assert self._norm_sam is not None
        norm_spans = self._norm_sam.find_all_byte_spans(norm_quote)
        if not norm_spans:
            return None

        mapped: list[ByteSpan] = []
        seen: set[ByteSpan] = set()
        for nspan in norm_spans:
            if nspan.start >= nspan.end:
                continue
            orig_start = self._norm_byte_orig_start[nspan.start]
            orig_end = self._norm_byte_orig_end[nspan.end - 1]
            if 0 <= orig_start < orig_end <= len(self._raw_bytes):
                bspan = ByteSpan(start=orig_start, end=orig_end)
                if bspan not in seen:
                    seen.add(bspan)
                    mapped.append(bspan)

        mapped.sort()
        if len(mapped) >= occurrence:
            return mapped[occurrence - 1]
        return None

    def slice_bytes(self, span: ByteSpan) -> str:
        """Decode the exact UTF-8 slice for `span` from the original episode bytes."""
        if not (0 <= span.start <= span.end <= len(self._raw_bytes)):
            raise ValueError(
                f"ByteSpan({span.start}, {span.end}) out of bounds for {len(self._raw_bytes)} bytes"
            )
        return self._raw_bytes[span.start : span.end].decode("utf-8")

    def export_gbnf_substring_rule(
        self,
        rule_name: str = "episode-quote",
        max_spans: int = 128,
    ) -> str:
        """Export a bounded GBNF grammar production restricting `rule_name` to verbatim
        substrings verified in this episode's Suffix Automaton.

        Suitable for local `llama.cpp` / `vLLM` constrained decoding.
        """
        if not _GBNF_RULE_NAME_RE.match(rule_name):
            raise ValueError(f"invalid GBNF rule_name: {rule_name!r}")
        if max_spans < 1:
            raise ValueError("max_spans must be >= 1")

        candidates: list[str] = []
        seen: set[str] = set()

        def _add(cand: str) -> None:
            if len(candidates) >= max_spans:
                return
            if not cand or cand in seen:
                return
            if self.contains(cand):
                seen.add(cand)
                candidates.append(cand)

        # 1. Full non-empty lines (trimmed)
        for line in self._text.splitlines():
            trimmed = line.strip()
            if trimmed:
                _add(trimmed)

        # 2. Clause / sentence segments
        for seg in _CLAUSE_SPLIT_RE.split(self._text):
            trimmed = seg.strip()
            if trimmed:
                _add(trimmed)

        # 3. Contiguous multi-word and single-word verbatim spans in deterministic source order
        token_matches = list(re.finditer(r"\S+", self._text))
        for window in (4, 3, 2, 1):
            if len(candidates) >= max_spans:
                break
            for i in range(0, max(0, len(token_matches) - window + 1)):
                if len(candidates) >= max_spans:
                    break
                c_start = token_matches[i].start()
                c_end = token_matches[i + window - 1].end()
                snippet = self._text[c_start:c_end]
                _add(snippet)

        if not candidates:
            return f'{rule_name} ::= ""\n'

        alternatives = " | ".join(f'"{_escape_gbnf_literal(c)}"' for c in candidates)
        return f"{rule_name} ::= {alternatives}\n"
