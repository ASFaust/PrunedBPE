#include <pybind11/functional.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "encoder.h"
#include "pretokenize.h"
#include "refine.h"
#include "trainer.h"

namespace py = pybind11;
using namespace pybind11::literals;
using namespace pbpe;

using OpTuple = std::tuple<int, int, int, int>;

static std::vector<Op> ops_from_py(const std::vector<OpTuple>& in) {
    std::vector<Op> ops;
    ops.reserve(in.size());
    for (const auto& [k, a, b, z] : in) ops.push_back({OpKind(k), a, b, z});
    return ops;
}

static std::vector<OpTuple> ops_to_py(const std::vector<Op>& in) {
    std::vector<OpTuple> out;
    out.reserve(in.size());
    for (const auto& op : in) out.emplace_back(int(op.kind), op.a, op.b, op.z);
    return out;
}

PYBIND11_MODULE(_core, m) {
    m.doc() = "PrunedBPE C++ core (use the prunedbpe package API instead of this module)";
    m.attr("MERGE") = int(MERGE);
    m.attr("DELETE") = int(DELETE);
    m.attr("GAP") = int(GAP);

    m.def(
        "gpt2_split",
        [](py::bytes data) {
            std::string_view v = data;
            std::vector<std::pair<size_t, size_t>> out;
            gpt2_split(v, out);
            py::list res;
            for (auto [o, l] : out) res.append(py::bytes(v.data() + o, l));
            return res;
        },
        "data"_a);
    m.def("default_threads", &default_threads,
          "Threads used when threads <= 0: $PRUNEDBPE_THREADS, else the usable cores (capped).");
    m.def(
        "gpt2_count",
        [](py::list docs, int threads, size_t region_bytes) {
            std::vector<std::string_view> views;  // the list keeps the bytes objects alive
            for (auto d : docs) {
                char* p;
                Py_ssize_t n;
                if (PyBytes_AsStringAndSize(d.ptr(), &p, &n) != 0) throw py::error_already_set();
                views.emplace_back(p, size_t(n));
            }
            std::vector<std::pair<std::string_view, int64_t>> counts;
            {
                py::gil_scoped_release release;
                counts = gpt2_count(views, threads, region_bytes);
            }
            py::list pieces, cs;
            for (const auto& [k, c] : counts) {
                pieces.append(py::bytes(k.data(), k.size()));
                cs.append(c);
            }
            return py::make_tuple(pieces, cs);
        },
        "docs"_a, "threads"_a = 0, "region_bytes"_a = 0);

    py::class_<Trainer>(m, "Trainer")
        .def(py::init<const std::vector<std::string>&, const std::vector<int64_t>&, bool, int, const std::string&,
                      const std::string&>(), "docs"_a,
             "weights"_a = std::vector<int64_t>{}, "gaps"_a = false, "space_prefix"_a = 0, "ban_start"_a = py::bytes(""),
             "ban_end"_a = py::bytes(""))
        .def(
            "train",
            [](Trainer& t, int vocab_size, bool recycle, int64_t min_pair_count, int64_t min_recycle_gain,
               int64_t max_ops, int gap_after, double gap_scale, double gap_freeze_weight, int gap_sample,
               py::object callback, int64_t callback_every) {
                TrainConfig cfg;
                cfg.vocab_size = vocab_size;
                cfg.recycle = recycle;
                cfg.min_pair_count = min_pair_count;
                cfg.min_recycle_gain = min_recycle_gain;
                cfg.max_ops = max_ops;
                cfg.gap_after = gap_after;
                cfg.gap_scale = gap_scale;
                cfg.gap_freeze_weight = gap_freeze_weight;
                cfg.gap_sample = gap_sample;
                int64_t i = 0;
                t.train(cfg, [&](const Op& op, const StepInfo& s) {
                    if (PyErr_CheckSignals() != 0) throw py::error_already_set();
                    if (!callback.is_none() && callback_every > 0 && ++i % callback_every == 0)
                        callback(OpTuple(int(op.kind), op.a, op.b, op.z), s.length, s.live);
                });
            },
            "vocab_size"_a, "recycle"_a = true, "min_pair_count"_a = 2, "min_recycle_gain"_a = 1,
            "max_ops"_a = -1, "gap_after"_a = 0, "gap_scale"_a = 1.0, "gap_freeze_weight"_a = 0.0,
            "gap_sample"_a = 256, "callback"_a = py::none(), "callback_every"_a = 1)
        .def("merge", &Trainer::merge)
        .def("gap_merge", &Trainer::gap_merge)
        .def("gap_count", &Trainer::gap_count)
        .def("arity", &Trainer::arity)
        .def("remove_token", &Trainer::remove_token)
        .def("ops", [](const Trainer& t) { return ops_to_py(t.ops()); })
        .def("lengths", [](const Trainer& t) {
            std::vector<int64_t> v;
            for (const auto& s : t.steps()) v.push_back(s.length);
            return v;
        })
        .def("live_counts", [](const Trainer& t) {
            std::vector<int32_t> v;
            for (const auto& s : t.steps()) v.push_back(s.live);
            return v;
        })
        .def_property_readonly("length", &Trainer::length)
        .def_property_readonly("live_tokens", &Trainer::live_tokens)
        .def_property_readonly("num_tokens", &Trainer::num_tokens)
        .def("is_alive", &Trainer::is_alive)
        .def("pair_count", &Trainer::pair_count)
        .def("token_count", &Trainer::token_count)
        .def("token_bytes", [](const Trainer& t, tok_t k) { return py::bytes(t.token_bytes(k)); })
        .def("expansion", &Trainer::expansion)
        .def("sequences", &Trainer::sequences)
        .def("verify", &Trainer::verify);

    py::class_<Refiner>(m, "Refiner", "Refinement under the shortest parse (csrc/refine.h).")
        .def(py::init([](const std::vector<std::string>& docs, const std::vector<OpTuple>& ops) {
            return Refiner(docs, ops_from_py(ops));
        }), "docs"_a, "ops"_a)
        .def("prune", [](Refiner& r, int target_live, int candidates, int threads) {
            py::gil_scoped_release release;
            r.prune(target_live, candidates, threads);
        }, "target_live"_a, "candidates"_a = 64, "threads"_a = 0)
        .def_property_readonly("live", &Refiner::live)
        .def("run", [](Refiner& r, int64_t min_pair_count, int64_t min_gain, int64_t max_replaces,
                       int candidates, int threads, int trials, bool exact_removal,
                       int space_prefix, const std::string& ban_start, const std::string& ban_end,
                       int exact_add) {
            RefineConfig cfg;
            cfg.min_pair_count = min_pair_count;
            cfg.min_gain = min_gain;
            cfg.max_replaces = max_replaces;
            cfg.candidates = candidates;
            cfg.threads = threads;
            cfg.trials = trials;
            cfg.exact_removal = exact_removal;
            cfg.space_prefix = space_prefix;
            cfg.ban_start = ban_start;
            cfg.ban_end = ban_end;
            cfg.exact_add = exact_add;
            py::gil_scoped_release release;
            r.run(cfg);
        }, "min_pair_count"_a = 2, "min_gain"_a = 1, "max_replaces"_a = -1, "candidates"_a = 64, "threads"_a = 0,
           "trials"_a = 0, "exact_removal"_a = true, "space_prefix"_a = 0,
           "ban_start"_a = py::bytes(""), "ban_end"_a = py::bytes(""), "exact_add"_a = 0)
        .def("ops", [](const Refiner& r) { return ops_to_py(r.ops()); })
        .def_property_readonly("length", &Refiner::length)
        .def("stats", [](const Refiner& r) {
            const RefineStats& s = r.stats();
            py::dict d;
            d["length_before"] = s.length_before;
            d["length_after"] = s.length_after;
            d["replaces"] = s.replaces;
            d["bound_gain"] = s.bound_gain;
            d["trial_replaces"] = s.trial_replaces;
            d["trial_gain"] = s.trial_gain;
            d["trial_fails"] = s.trial_fails;
            d["pruned"] = s.pruned;
            d["add_evals"] = s.add_evals;
            d["prune_cost"] = s.prune_cost;
            d["shortfalls"] = s.shortfalls;
            d["segments"] = s.segments;
            d["segment_bytes"] = s.segment_bytes;
            return d;
        })
        .def("verify", &Refiner::verify);

    py::class_<Segmenter>(m, "Segmenter",
                          "Shortest segmentation into a fixed vocabulary (list of bytes; empty = dead id).")
        .def(py::init([](const std::vector<std::string>& vocab) { return Segmenter(vocab); }), "vocab"_a)
        .def("encode", [](const Segmenter& s, const std::string& text) {
            std::vector<int32_t> ids;
            {
                py::gil_scoped_release release;
                ids = s.encode(text);
            }
            return py::bytes(reinterpret_cast<const char*>(ids.data()), ids.size() * sizeof(int32_t));
        }, "data"_a, "Token ids as raw int32 (native byte order): use numpy.frombuffer or array('i').");

    py::class_<Encoder>(m, "Encoder")
        .def(py::init([](const std::vector<OpTuple>& ops) { return Encoder(ops_from_py(ops)); }), "ops"_a)
        .def("encode", &Encoder::encode, "data"_a, py::call_guard<py::gil_scoped_release>())
        .def("encode_internal", &Encoder::encode_internal, "data"_a, py::call_guard<py::gil_scoped_release>())
        .def("encode_batch", &Encoder::encode_batch, "data"_a, "threads"_a = 0,
             py::call_guard<py::gil_scoped_release>())
        .def("encode_shortest", &Encoder::encode_shortest, "data"_a, py::call_guard<py::gil_scoped_release>())
        .def("encode_batch_shortest", &Encoder::encode_batch_shortest, "data"_a, "threads"_a = 0,
             py::call_guard<py::gil_scoped_release>())
        .def("decode", [](const Encoder& e, const std::vector<int32_t>& ids) { return py::bytes(e.decode(ids)); })
        .def_property_readonly("vocab_size", &Encoder::vocab_size)
        .def("vocab", [](const Encoder& e) {
            py::list out;
            for (const auto& s : e.vocab()) out.append(py::bytes(s));
            return out;
        })
        .def("encode_pretokenized", &Encoder::encode_pretokenized, "data"_a,
             py::call_guard<py::gil_scoped_release>())
        .def("encode_batch_pretokenized", &Encoder::encode_batch_pretokenized, "data"_a, "threads"_a = 0,
             py::call_guard<py::gil_scoped_release>())
        .def("ext_to_int", &Encoder::ext_to_int)
        .def("arities", &Encoder::arities)
        .def("prefixes", [](const Encoder& e) {
            py::list out;
            for (const auto& s : e.prefixes()) out.append(py::bytes(s));
            return out;
        })
        .def("ops", [](const Encoder& e) { return ops_to_py(e.ops()); });
}
