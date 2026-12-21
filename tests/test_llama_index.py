"""The LlamaIndex drop-ins give exactly the same chunks and nodes."""

import pickle
import re

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

pytest.importorskip("llama_index.core")

from llama_index.core import Document
from llama_index.core.node_parser import SentenceSplitter as LISentence
from llama_index.core.node_parser import TokenTextSplitter as LIToken
from llama_index.core.node_parser.text.utils import split_by_sentence_tokenizer_internal
from nltk.tokenize.punkt import PunktParameters, PunktSentenceTokenizer

from fast_text_splitter._punkt import fast_sentence_splitter
from fast_text_splitter.llama_index import SentenceSplitter, TokenTextSplitter

PAIRS = [(LISentence, SentenceSplitter), (LIToken, TokenTextSplitter)]
_TOKEN = re.compile(r"\w{1,4}|[^\w\s]|\s+")


def tokenizer(text):
    return _TOKEN.findall(text)


TEXT = ("Dr. Smith (no relation) paid $3.50 at 5 p.m. for it. Was it worth it?! \"Yes.\" J. R. said so... Maybe.\n"
        "Überprüfung naïve café, 検索 拡張 生成。 See e.g. a.b.c for more [1]. OK!\n\n\n") * 20

# Everything Punkt treats specially, plus odd whitespace (U+001C is whitespace
# to str.isspace() but not to the regex module).
BITS = st.sampled_from(list("aB1._,;:-()[]{}\"'`?! \n\t*@é漢“”’«»") + [
    "\xa0", "\u2003", "\x1c", "\x85", ". ", ".. ", "word", "No", "x.", "J. ", "e.g. ", "3.5", "Mr. ", "... ",
    "--", ".) ", "?!", ". . . ", ".\n\n", "12. ", ".” "])
texts = st.lists(BITS, max_size=80).map("".join)


@settings(max_examples=4000, deadline=None)
@given(texts)
def test_sentences_match_nltk(text):
    punkt = PunktSentenceTokenizer()
    fast = fast_sentence_splitter(punkt)
    assert fast is not None, "NLTK changed; the fast path is off"
    assert fast(text) == split_by_sentence_tokenizer_internal(text, punkt)


def test_trained_or_customised_punkt_is_left_alone():
    params = PunktParameters()
    params.abbrev_types.add("dr")
    assert fast_sentence_splitter(PunktSentenceTokenizer(params)) is None

    class Mine(PunktSentenceTokenizer):
        pass

    assert fast_sentence_splitter(Mine()) is None


@settings(max_examples=800, deadline=None)
@given(texts, st.integers(4, 60), st.floats(0, 0.9), st.sampled_from(PAIRS))
def test_fuzz_split_text(text, size, overlap_frac, pair):
    kw = dict(chunk_size=size, chunk_overlap=int(size * overlap_frac), tokenizer=tokenizer)
    theirs, ours = (cls(**kw) for cls in pair)
    assert ours.split_text(text) == theirs.split_text(text)


@pytest.mark.parametrize("theirs,ours", PAIRS)
@pytest.mark.parametrize("size,overlap", [(30, 5), (100, 20), (1024, 200)])
def test_nodes_with_metadata(theirs, ours, size, overlap):
    docs = [Document(text=TEXT, metadata={"file": "a.txt"}, id_="1"), Document(text="Short.", id_="2")]

    def nodes(cls):
        return [(n.text, n.metadata, n.start_char_idx, n.end_char_idx, n.ref_doc_id)
                for n in cls(chunk_size=size, chunk_overlap=overlap).get_nodes_from_documents(docs)]

    assert nodes(ours) == nodes(theirs)


@pytest.mark.parametrize("theirs,ours", PAIRS)
def test_fewer_tokenizer_calls(theirs, ours):
    calls = {}
    for cls in (theirs, ours):
        seen = calls[cls] = []
        cls(chunk_size=40, chunk_overlap=8, tokenizer=lambda t: seen.append(t) or tokenizer(t)).split_text(TEXT)
    assert set(calls[ours]) == set(calls[theirs])
    assert len(calls[ours]) == len(set(calls[ours]))


@pytest.mark.parametrize("theirs,ours", PAIRS)
def test_errors_subclasses_pickle_and_custom_functions(theirs, ours):
    def bad(text):
        raise ValueError("no")

    with pytest.raises(ValueError, match="no"):
        ours(tokenizer=bad).split_text("a")
    s = ours(chunk_size=50, chunk_overlap=5)
    want = theirs(chunk_size=50, chunk_overlap=5).split_text(TEXT)
    assert s.split_text(TEXT) == want
    assert pickle.loads(pickle.dumps(s)).split_text(TEXT) == want
    assert s.to_dict() == theirs(chunk_size=50, chunk_overlap=5, id_func=s.id_func,
                                 callback_manager=s.callback_manager).to_dict()

    class Shouting(ours):
        def _merge(self, splits, chunk_size):
            return [c.upper() for c in super()._merge(splits, chunk_size)]

    assert Shouting(chunk_size=50, chunk_overlap=5).split_text(TEXT) == [c.upper() for c in want]


def test_own_sentence_tokenizer_is_used():
    kw = dict(chunk_size=20, chunk_overlap=0, tokenizer=tokenizer, chunking_tokenizer_fn=lambda t: t.split("a"))
    assert SentenceSplitter(**kw).split_text(TEXT) == LISentence(**kw).split_text(TEXT)
