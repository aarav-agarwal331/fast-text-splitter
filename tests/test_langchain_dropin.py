from langchain_text_splitters import RecursiveCharacterTextSplitter as LC

from fast_text_splitter.langchain import RecursiveCharacterTextSplitter as FS

TEXT = "First paragraph here.\n\nSecond one, a bit longer than the first.\n\n" * 30


def test_split_documents_with_metadata_and_start_index():
    kw = dict(chunk_size=80, chunk_overlap=15, add_start_index=True)
    a = LC(**kw).create_documents([TEXT], metadatas=[{"src": "x"}])
    b = FS(**kw).create_documents([TEXT], metadatas=[{"src": "x"}])
    assert [(d.page_content, d.metadata) for d in a] == [(d.page_content, d.metadata) for d in b]


def test_uses_cpp_path_by_default():
    assert FS(chunk_size=50, chunk_overlap=0)._fast is not None


def test_falls_back_for_regex_and_custom_length():
    s = FS(chunk_size=50, chunk_overlap=0, separators=[r"\n+"], is_separator_regex=True)
    assert s._fast is None
    assert s.split_text(TEXT) == LC(chunk_size=50, chunk_overlap=0, separators=[r"\n+"],
                                    is_separator_regex=True).split_text(TEXT)
    words = FS(chunk_size=10, chunk_overlap=0, length_function=lambda t: len(t.split()))
    assert words._fast is None
