"""Benchmark fast-text-splitter against LangChain on the same text and settings.

    python bench/bench.py            # prints a markdown table
    python bench/bench.py --mb 50    # bigger corpus
    python bench/bench.py --language python   # code splitting via from_language
    python bench/bench.py --language markdown # also rst, vb6, latex (synthetic)
    python bench/bench.py --tiktoken cl100k_base --chunk-size 256 --overlap 32 --mb 5
                                              # token counting (needs tiktoken)

Corpus: paragraphs of varied-length sentences with a fixed random seed, so the
run is reproducible. Every run also checks that both produce the same chunks.
"""

import argparse
import os
import random
import time

from langchain_text_splitters import RecursiveCharacterTextSplitter as LC

from fast_text_splitter import RecursiveSplitter
from fast_text_splitter.langchain import RecursiveCharacterTextSplitter as FS

WORDS = ("the model retrieves relevant chunks from a vector store before generating "
         "an answer embeddings attention token context window latency throughput "
         "überprüfung naïve café 検索 拡張 生成").split()


def make_docs(total_mb: float, seed: int = 0) -> list[str]:
    rng = random.Random(seed)
    docs, size = [], 0
    while size < total_mb * 1_000_000:
        paras = []
        for _ in range(rng.randint(3, 40)):
            sents = [" ".join(rng.choices(WORDS, k=rng.randint(4, 30))).capitalize() + "."
                     for _ in range(rng.randint(1, 8))]
            paras.append(" ".join(sents))
        doc = "\n\n".join(paras)
        docs.append(doc)
        size += len(doc.encode())
    return docs


def make_python_docs(total_mb: float) -> list[str]:
    """Real code: the standard library's own .py files, in a fixed order."""
    import sysconfig
    from pathlib import Path

    docs, size = [], 0
    while size < total_mb * 1_000_000:
        for path in sorted(Path(sysconfig.get_paths()["stdlib"]).glob("*.py")):
            doc = path.read_text(encoding="utf-8", errors="replace")
            docs.append(doc)
            size += len(doc.encode())
            if size >= total_mb * 1_000_000:
                break
    return docs


def make_markup_docs(language: str, total_mb: float, seed: int = 0) -> list[str]:
    """Synthetic Markdown / RST / VB6 / LaTeX documents built from prose
    paragraphs, so every separator of that language shows up."""
    rng = random.Random(seed)
    prose = make_docs(total_mb, seed)
    para = [p for d in prose for p in d.split("\n\n")]
    docs, size, k = [], 0, 0

    def p():
        nonlocal k
        k += 1
        return para[k % len(para)]

    while size < total_mb * 1_000_000:
        parts = []
        for _ in range(rng.randint(5, 40)):
            if language == "markdown":
                parts.append(rng.choice([f"{'#' * rng.randint(1, 6)} {p()[:40]}", p(), p(),
                                         "```\nx = 1\n```", "***", "---", f"- {p()[:60]}"]))
            elif language == "rst":
                title = p()[:30]
                parts.append(rng.choice([f"{title}\n{'=' * len(title)}", f"{title}\n{'-' * len(title)}",
                                         p(), p(), ".. note::", f"* {p()[:60]}"]))
            elif language == "vb6":
                name = "".join(rng.choices("abcdefgh", k=6))
                body = "\n".join(f"    ' {line}" for line in p()[:200].split(". "))
                parts.append(rng.choice([
                    f"Public Sub {name}()\n{body}\nEnd Sub",
                    f"Private Function {name}() As Long\n    If x Then\n{body}\n    Else\n{body}\n    End If\nEnd Function",
                    f"Public Property Get {name}()\n    Select Case y\n    Case 1\n{body}\n    End Select\nEnd Property",
                    f"Sub {name}()\n    For i = 1 To 10\n{body}\n    Next\n    Do While z\n    Loop\nEnd Sub",
                ]))
            else:  # latex
                parts.append(rng.choice([f"\\section{{{p()[:30]}}}", f"\\subsection{{{p()[:30]}}}", p(), p(),
                                         f"\\begin{{itemize}}\n\\item {p()[:60]}\n\\end{{itemize}}"]))
        doc = "\n\n".join(parts) + "\n"
        docs.append(doc)
        size += len(doc.encode())
    return docs


LANGUAGES = {"python": "PYTHON", "markdown": "MARKDOWN", "rst": "RST", "vb6": "VISUALBASIC6", "latex": "LATEX"}


def timeit(fn, repeat=3):
    best = float("inf")
    for _ in range(repeat):
        t = time.perf_counter()
        out = fn()
        best = min(best, time.perf_counter() - t)
    return best, out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mb", type=float, default=20)
    p.add_argument("--chunk-size", type=int, default=1000)
    p.add_argument("--overlap", type=int, default=200)
    p.add_argument("--language", choices=sorted(LANGUAGES), default=None,
                   help="use from_language: python = the stdlib's own source, others synthetic")
    p.add_argument("--tiktoken", metavar="ENCODING", default=None,
                   help="count tokens with from_tiktoken_encoder (chunk sizes are then in tokens)")
    a = p.parse_args()

    kw = dict(chunk_size=a.chunk_size, chunk_overlap=a.overlap)
    if a.language:
        from langchain_text_splitters import Language

        lang = Language[LANGUAGES[a.language]]
        docs = make_python_docs(a.mb) if a.language == "python" else make_markup_docs(a.language, a.mb)
        lc = LC.from_language(lang, **kw)
        fs = FS.from_language(lang, **kw)
        assert fs._fast is not None
    elif a.tiktoken:
        docs = make_docs(a.mb)
        lc = LC.from_tiktoken_encoder(encoding_name=a.tiktoken, **kw)
        fs = FS.from_tiktoken_encoder(encoding_name=a.tiktoken, **kw)
        assert fs._memo is not None
    else:
        docs = make_docs(a.mb)
        lc = LC(**kw)
        fs = RecursiveSplitter(**kw)

    t_lc, out_lc = timeit(lambda: [lc.split_text(d) for d in docs])
    t_fs, out_fs = timeit(lambda: [fs.split_text(d) for d in docs])
    t_par, out_par = timeit(lambda: fs.split_texts(docs))
    assert out_lc == out_fs == out_par, "outputs differ!"

    cores = os.cpu_count()
    kind = a.language or (f"prose, tiktoken {a.tiktoken}" if a.tiktoken else "prose")
    print(f"{len(docs)} docs ({kind}), {a.mb:g} MB, chunk_size={a.chunk_size}, overlap={a.overlap}, {cores} cores\n")
    print("| splitter | time | MB/s | speedup |")
    print("|---|---:|---:|---:|")
    rows = [("langchain-text-splitters", t_lc), ("fast-text-splitter (1 thread)", t_fs)]
    if not a.tiktoken:  # token counting runs in Python, one text at a time
        rows.append((f"fast-text-splitter split_texts ({cores} threads)", t_par))
    for name, t in rows:
        print(f"| {name} | {t:.2f}s | {a.mb / t:.1f} | {t_lc / t:.1f}x |")
    print("\nOutputs identical: yes")


if __name__ == "__main__":
    main()
