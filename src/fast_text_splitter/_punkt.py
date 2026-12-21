"""Sentence spans exactly like NLTK's untrained PunktSentenceTokenizer.

LlamaIndex splits sentences with ``PunktSentenceTokenizer()``: no trained
abbreviations, collocations or sentence starters. In that setup most decisions
are always the same ("word. Next" is a sentence end), so the C++ scan answers
those itself and asks NLTK only about the rest: initials, numbers, ellipses,
e-mail addresses, "?!" and so on.
"""

from __future__ import annotations

import functools
import inspect
import re
from typing import Any, Callable

from ._core import punkt_breaks

_MAX_CACHED = 1 << 16

# The regex the C++ scan implements, from nltk.tokenize.punkt. If a future NLTK
# changes it, we notice and leave everything to NLTK.
_PERIOD_CONTEXT = "%(SentEndChars)s(?=(?P<after_tok>%(NonWord)s|\\s+(?P<next_tok>\\S+)))"


def _strip_verbose(pattern: str) -> str:
    lines = (line.split(" #", 1)[0] for line in pattern.splitlines())
    return "".join("".join(line.split()) for line in lines)


@functools.lru_cache(maxsize=4)
def _closing_characters(non_word: str, realign_re: Any) -> tuple[str, frozenset[str]]:
    # Which characters count as closing punctuation differs between NLTK
    # versions, so ask its own patterns.
    bmp = "".join(map(chr, range(0xD800))) + "".join(map(chr, range(0xE000, 0x10000)))
    return "".join(re.findall(non_word, bmp)), frozenset(c for c in bmp if realign_re.match(c + " "))


def fast_sentence_splitter(punkt: Any) -> Callable[[str], list[str]] | None:
    """``split(text) -> sentences`` with the same result as cutting ``text`` at
    the start of every span of ``punkt.span_tokenize``, or None if ``punkt``
    isn't the plain untrained tokenizer this knows how to speed up."""
    from nltk.tokenize.punkt import PunktLanguageVars, PunktSentenceTokenizer, PunktToken

    params, lang = getattr(punkt, "_params", None), getattr(punkt, "_lang_vars", None)
    if (
        type(punkt) is not PunktSentenceTokenizer
        or type(lang) is not PunktLanguageVars
        or punkt._Token is not PunktToken
        or params.abbrev_types or params.collocations or params.sent_starters or any(params.ortho_context.values())
        or tuple(lang.sent_end_chars) != (".", "?", "!")
        or _strip_verbose(lang._period_context_fmt) != _PERIOD_CONTEXT
        or "realign" not in "".join(inspect.signature(punkt.span_tokenize).parameters)
    ):
        return None

    realign_re = lang.re_boundary_realignment
    closing, may_realign = _closing_characters(lang._re_non_word_chars, realign_re)

    known: dict[str, bool] = {}

    def decide(context: str) -> bool:
        answer = known.get(context)
        if answer is None:
            if len(known) >= _MAX_CACHED:
                known.clear()
            answer = known[context] = punkt.text_contains_sentbreak(context)
        return answer

    def split(text: str) -> list[str]:
        # Punkt uses the `regex` module, whose \s leaves out U+001C to U+001F,
        # unlike re and str.isspace(). Too rare to be worth two code paths.
        if "\x1c" in text or "\x1d" in text or "\x1e" in text or "\x1f" in text:
            starts = [start for start, _ in punkt.span_tokenize(text)]
        else:
            starts = []
            start = realign = 0
            for end, next_start in punkt_breaks(text, closing, decide):
                # _realign_boundaries: closing punctuation at the start of the
                # next sentence belongs to this one.
                begin = start + realign
                m = None
                if next_start < len(text) and text[next_start] in may_realign:
                    m = realign_re.match(text[next_start:])
                if m:
                    starts.append(begin)
                    realign = m.end()
                else:
                    if begin < end:
                        starts.append(begin)
                    realign = 0
                start = next_start
            begin = start + realign
            if begin < len(text.rstrip()):
                starts.append(begin)
        ends = starts[1:]
        ends.append(len(text))
        return [text[b:e] for b, e in zip(starts, ends)]

    return split
