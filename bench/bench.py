"""Benchmark fast-text-splitter against LangChain on the same text and settings.

    python bench/bench.py            # prints a markdown table
    python bench/bench.py --mb 50    # bigger corpus
    python bench/bench.py --language python   # code splitting via from_language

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
    p.add_argument("--language", choices=["python"], default=None,
                   help="split real code with from_language instead of prose")
    a = p.parse_args()

    kw = dict(chunk_size=a.chunk_size, chunk_overlap=a.overlap)
    if a.language:
        from langchain_text_splitters import Language

        docs = make_python_docs(a.mb)
        lc = LC.from_language(Language.PYTHON, **kw)
        fs = FS.from_language(Language.PYTHON, **kw)
        assert fs._fast is not None
    else:
        docs = make_docs(a.mb)
        lc = LC(**kw)
        fs = RecursiveSplitter(**kw)

    t_lc, out_lc = timeit(lambda: [lc.split_text(d) for d in docs])
    t_fs, out_fs = timeit(lambda: [fs.split_text(d) for d in docs])
    t_par, out_par = timeit(lambda: fs.split_texts(docs))
    assert out_lc == out_fs == out_par, "outputs differ!"

    cores = os.cpu_count()
    kind = f"{a.language} code" if a.language else "prose"
    print(f"{len(docs)} docs ({kind}), {a.mb:g} MB, chunk_size={a.chunk_size}, overlap={a.overlap}, {cores} cores\n")
    print("| splitter | time | MB/s | speedup |")
    print("|---|---:|---:|---:|")
    for name, t in [("langchain-text-splitters", t_lc), ("fast-text-splitter (1 thread)", t_fs),
                    (f"fast-text-splitter split_texts ({cores} threads)", t_par)]:
        print(f"| {name} | {t:.2f}s | {a.mb / t:.1f} | {t_lc / t:.1f}x |")
    print("\nOutputs identical: yes")


if __name__ == "__main__":
    main()
