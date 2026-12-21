"""Benchmark the LangChain (tokens), LlamaIndex and Haystack drop-ins on your own text files.

    git clone --depth 1 https://github.com/python/peps
    pip install "fast-text-splitter[langchain,llama-index,haystack,tiktoken]"
    python bench/bench_integrations.py "peps/peps/*.rst"

Every line also checks that both give the same chunks. Libraries that aren't
installed are skipped.
"""

import argparse
import glob
import logging
import os
import time


def best_of(fn, repeat):
    best, out = float("inf"), None
    for _ in range(repeat):
        t = time.perf_counter()
        out = fn()
        best = min(best, time.perf_counter() - t)
    return best, out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("files", help="glob of text files")
    p.add_argument("--mb", type=float, default=5)
    p.add_argument("--repeat", type=int, default=2)
    a = p.parse_args()
    logging.disable(logging.WARNING)

    docs, size = [], 0
    for path in sorted(glob.glob(a.files)):
        if size >= a.mb * 1e6:
            break
        docs.append(open(path, encoding="utf-8", errors="replace").read())
        size += len(docs[-1])
    print(f"{len(docs)} files, {size / 1e6:.1f} MB, {os.cpu_count()} cores\n")
    print("| splitter | original | fast-text-splitter | |\n|---|---:|---:|---:|")

    def compare(name, theirs, ours):
        t, want = best_of(theirs, a.repeat)
        o, got = best_of(ours, a.repeat)
        assert got == want, f"{name}: outputs differ!"
        print(f"| {name} | {t:.2f} s | {o:.2f} s | {t / o:.1f}x |", flush=True)

    sizes = [(256, 32), (1024, 200)]
    try:
        import langchain_text_splitters as theirs

        import fast_text_splitter.langchain as ours
    except ImportError:
        pass
    else:
        for size, overlap in sizes:
            x, y = (m.RecursiveCharacterTextSplitter.from_tiktoken_encoder(
                encoding_name="cl100k_base", chunk_size=size, chunk_overlap=overlap, disallowed_special=())
                for m in (theirs, ours))
            compare(f"LangChain RecursiveCharacterTextSplitter, {size} tokens",
                    lambda: [x.split_text(d) for d in docs], lambda: [y.split_text(d) for d in docs])
    try:
        import llama_index.core.node_parser as theirs

        import fast_text_splitter.llama_index as ours
    except ImportError:
        pass
    else:
        for name in ("SentenceSplitter", "TokenTextSplitter"):
            for size, overlap in sizes:
                x, y = (getattr(m, name)(chunk_size=size, chunk_overlap=overlap) for m in (theirs, ours))
                compare(f"LlamaIndex {name}, {size} tokens",
                        lambda: [x.split_text(d) for d in docs], lambda: [y.split_text(d) for d in docs])
    try:
        import haystack.components.preprocessors as theirs
        from haystack import Document

        import fast_text_splitter.haystack as ours
    except ImportError:
        pass
    else:
        hdocs = [Document(content=d) for d in docs]
        for overlap in (0, 20):
            x, y = (m.RecursiveDocumentSplitter(split_length=200, split_overlap=overlap) for m in (theirs, ours))
            x.warm_up(), y.warm_up()
            compare(f"Haystack RecursiveDocumentSplitter, 200 words, overlap {overlap}",
                    lambda: x.run(hdocs), lambda: y.run(hdocs))


if __name__ == "__main__":
    main()
