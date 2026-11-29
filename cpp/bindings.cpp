// Python bindings.
//
// Input: we read the str's internal buffer directly (PyUnicode_KIND / DATA),
// no copy. Output: each chunk becomes a new str built straight from a slice
// of that buffer with PyUnicode_FromKindAndData.
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <atomic>
#include <optional>
#include <thread>

#include "splitter.hpp"

namespace py = pybind11;
using namespace fastsplit;

namespace {

KeepSeparator parse_keep(const py::object& keep) {
    // LangChain accepts True / False / "start" / "end". True means "start".
    if (py::isinstance<py::bool_>(keep))
        return keep.cast<bool>() ? KeepSeparator::Start : KeepSeparator::None;
    if (py::isinstance<py::str>(keep)) {
        auto s = keep.cast<std::string>();
        if (s == "start") return KeepSeparator::Start;
        if (s == "end") return KeepSeparator::End;
    }
    throw py::value_error("keep_separator must be True, False, 'start' or 'end'");
}

// The raw view of a Python str. Valid as long as the str object is alive.
struct RawStr {
    int kind;
    const void* data;
    std::size_t length;
};

RawStr raw(PyObject* s) {
    if (!PyUnicode_Check(s)) throw py::type_error("expected str");
#if PY_VERSION_HEX < 0x030C0000
    // Before 3.12 a str could still be in the old wchar_t form; make it canonical.
    if (PyUnicode_READY(s) != 0) throw py::error_already_set();
#endif
    return RawStr{static_cast<int>(PyUnicode_KIND(s)), PyUnicode_DATA(s),
                  static_cast<std::size_t>(PyUnicode_GET_LENGTH(s))};
}

py::list to_python(const RawStr& src, const std::vector<Chunk>& chunks) {
    py::list out(chunks.size());
    for (std::size_t i = 0; i < chunks.size(); ++i) {
        const Chunk& c = chunks[i];
        PyObject* o;
        if (c.owned) {
            o = PyUnicode_FromKindAndData(PyUnicode_4BYTE_KIND, c.text.data(),
                                          static_cast<Py_ssize_t>(c.text.size()));
        } else {
            const char* base = static_cast<const char*>(src.data) + c.span.b * src.kind;
            o = PyUnicode_FromKindAndData(src.kind, base, static_cast<Py_ssize_t>(c.span.size()));
        }
        if (!o) throw py::error_already_set();
        PyList_SET_ITEM(out.ptr(), static_cast<Py_ssize_t>(i), o);  // steals the reference
    }
    return out;
}

}  // namespace

PYBIND11_MODULE(_core, m) {
    m.doc() = "C++ core of fast-text-splitter";

    py::class_<RecursiveSplitter>(m, "RecursiveSplitter")
        .def(py::init([](std::size_t chunk_size, std::size_t chunk_overlap,
                         std::optional<std::vector<std::u32string>> separators,
                         py::object keep_separator, bool strip_whitespace) {
                 Options o;
                 o.chunk_size = chunk_size;
                 o.chunk_overlap = chunk_overlap;
                 if (separators) o.separators = *separators;
                 o.keep = parse_keep(keep_separator);
                 o.strip_whitespace = strip_whitespace;
                 return RecursiveSplitter(std::move(o));
             }),
             py::arg("chunk_size") = 4000, py::arg("chunk_overlap") = 200,
             py::arg("separators") = py::none(), py::arg("keep_separator") = true,
             py::arg("strip_whitespace") = true)

        .def("split_text",
             [](const RecursiveSplitter& self, const py::str& text) {
                 RawStr r = raw(text.ptr());
                 std::vector<Chunk> chunks;
                 {
                     // Strings are immutable and `text` holds a reference, so
                     // the buffer stays valid while other Python threads run.
                     py::gil_scoped_release release;
                     chunks = self.split(r.kind, r.data, r.length);
                 }
                 return to_python(r, chunks);
             },
             py::arg("text"), "Split one text. Same output as LangChain's split_text.")

        .def("split_texts",
             [](const RecursiveSplitter& self, const py::list& texts, unsigned threads) {
                 // Collect raw views while holding the GIL. `texts` keeps the
                 // str objects alive for the whole call.
                 std::vector<RawStr> raws;
                 raws.reserve(texts.size());
                 for (auto t : texts) raws.push_back(raw(t.ptr()));

                 std::vector<std::vector<Chunk>> results(raws.size());
                 {
                     py::gil_scoped_release release;
                     if (threads == 0) threads = std::max(1u, std::thread::hardware_concurrency());
                     threads = static_cast<unsigned>(std::min<std::size_t>(threads, std::max<std::size_t>(1, raws.size())));
                     // Shared counter: each worker grabs the next document.
                     // Documents differ a lot in size, so this balances better
                     // than giving each thread a fixed slice.
                     std::atomic<std::size_t> next{0};
                     auto worker = [&] {
                         for (std::size_t i; (i = next.fetch_add(1)) < raws.size();)
                             results[i] = self.split(raws[i].kind, raws[i].data, raws[i].length);
                     };
                     std::vector<std::thread> pool;
                     for (unsigned t = 1; t < threads; ++t) pool.emplace_back(worker);
                     worker();
                     for (auto& th : pool) th.join();
                 }
                 py::list out(raws.size());
                 for (std::size_t i = 0; i < raws.size(); ++i)
                     out[i] = to_python(raws[i], results[i]);
                 return out;
             },
             py::arg("texts"), py::arg("threads") = 0,
             "Split many texts in parallel. threads=0 uses every core.")

        .def_property_readonly("chunk_size", [](const RecursiveSplitter& s) { return s.options().chunk_size; })
        .def_property_readonly("chunk_overlap", [](const RecursiveSplitter& s) { return s.options().chunk_overlap; });
}
