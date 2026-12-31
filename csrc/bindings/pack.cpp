#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include <cstddef>
#include <cstdint>
#include <format>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "artlite/awq_rows.h"
#include "artlite/error.h"
#include "artlite/lora.h"
#include "artlite/memory.h"
#include "artlite/panels.h"
#include "artlite/paro_rounds.h"
#include "artlite/slot_pack.h"
#include "artlite/tap_mix.h"
#include "artlite/tile_pack.h"
#include "bindings/bindings.h"

using namespace nb::literals;

namespace {

// The callers' mappings of whole files: (path, mapping)
using Files = std::vector<std::pair<std::string, artlite::bindings::Array<const uint8_t>>>;

}  // namespace

namespace artlite::bindings {

void bind_pack(nb::module_& m) {
  m.def(
      "pack_tiles",
      [](Array<uint8_t> out, const nb::typed<nb::list, nb::tuple>& blocks, unsigned threads, const Files& files,
         std::optional<Array<const uint16_t>> iq1_masks, int64_t item_rows) {
        using Rows = Array<const int64_t, 2>;
        using Raw = Array<const uint8_t, 2>;
        std::vector<artlite::PackBlock> bs;
        bs.reserve(blocks.size());
        for (nb::handle h : blocks) {
          auto t = nb::cast<nb::tuple>(h);
          if (t.size() != 14 && t.size() != 17 && (t.size() < 19 || t.size() > 21) && t.size() != 23)
            throw artlite::Error("pack_tiles: a block is a tuple of 14 (or 17: with tile0, pair, col_tiles; 19: and k0, "
                                 "k_bytes; 20: and qt; 21: and bias; 23: and digits, digit0)");
          artlite::PackBlock b{};
          b.fmt = artlite::tile_format(nb::cast<std::string>(t[0]));
          b.R = nb::cast<int>(t[1]);
          b.S = nb::cast<size_t>(t[2]);
          b.nsb = nb::cast<int>(t[3]);
          b.n_kc = nb::cast<int>(t[4]);
          b.kc_group = nb::cast<int>(t[5]);
          b.n_rt = nb::cast<int>(t[6]);
          b.rt0 = nb::cast<int>(t[7]);
          b.offset = nb::cast<size_t>(t[8]);
          b.col_stride = nb::cast<size_t>(t[9]);
          b.row_sb = nb::cast<int>(t[12]);
          b.G = nb::cast<int>(t[13]);
          if (t.size() >= 17) {
            b.tile0 = nb::cast<int64_t>(t[14]);
            b.pair = nb::cast<int>(t[15]);
            b.col_tiles = nb::cast<int64_t>(t[16]);
          }
          if (t.size() >= 19) {
            b.k0 = nb::cast<size_t>(t[17]);
            b.k_bytes = nb::cast<size_t>(t[18]);
          }
          if (t.size() >= 20) b.qt = nb::cast<int>(t[19]);
          const size_t row_bytes = size_t(b.row_sb) * artlite::block_bytes(b.fmt);
          for (nb::handle r : nb::cast<nb::list>(t[10])) {
            auto raw = nb::cast<Raw>(r, false);
            if (b.k_bytes) {  // (a K slice: the tensors' rows whole, of one width)
              if (b.row_stride && raw.shape(1) != b.row_stride)
                throw artlite::Error("pack_tiles: a K slice's tensors have rows of one width");
              b.row_stride = raw.shape(1);
            } else if (raw.shape(1) != row_bytes)
              throw artlite::Error(std::format("pack_tiles: tensor rows of {} bytes, the block's are {}",
                                               raw.shape(1), row_bytes));
            b.tensors.emplace_back(raw.data(), static_cast<int64_t>(raw.shape(0)));
          }
          auto rows = nb::cast<Rows>(t[11], false);
          b.rows = rows.data();
          b.cols = static_cast<int>(rows.shape(0));
          b.n = static_cast<int64_t>(rows.shape(1));
          const auto per_row = [&](nb::handle x) -> const float* {  // (None, or a value per stacked row)
            if (x.is_none()) return nullptr;
            auto values = nb::cast<Array<const float>>(x, false);
            int64_t total = 0;
            for (const auto& s : b.tensors) total += s.second;
            if (static_cast<int64_t>(values.shape(0)) != total)
              throw artlite::Error(std::format("pack_tiles: {} biases of {} stacked rows", values.shape(0), total));
            return values.data();
          };
          if (t.size() >= 21) b.bias = per_row(t[20]);
          if (t.size() == 23) {
            b.digits = per_row(t[21]);
            b.digit0 = nb::cast<int>(t[22]);
          }
          bs.push_back(std::move(b));
        }
        artlite::PackOptions opt{threads, item_rows};
        for (const auto& [path, map] : files) opt.files.push_back({path, map.data(), map.shape(0)});
        if (iq1_masks) {
          if (iq1_masks->shape(0) != 2048) throw artlite::Error("pack_tiles: iq1_masks holds the grid's 2048 entries");
          opt.iq1_masks = iq1_masks->data();
        }
        nb::gil_scoped_release release_gil;
        artlite::pack_tiles(out.data(), out.shape(0), bs, opt);
      },
      "out"_a.noconvert(), "blocks"_a, "threads"_a = 0, "files"_a.noconvert() = Files(), "iq1_masks"_a = nb::none(),
      "item_rows"_a = 0,
      "Pack weight tiles (every tile format: bit-identical to the formats' pack_tile) into out. A block: "
      "(format, R, S, nsb, n_kc, kc_group, n_rt, rt0, offset, col_stride, tensors, rows, row_sb, G) as "
      "decode.image.TileImage.pack builds it (format: a tile format, BFP16 as \"BFP16/BF16\", \"BFP16/F16\" or "
      "\"BFP16/F32\" by its tensors' type; tensors: (rows, row bytes) uint8 arrays of GGUF blocks, stacked; rows: "
      "(columns, n) int64 stacked row indices, -1 a zero row (BFP16/F32: 2 i + p is plane p of row i); row_sb: a "
      "tensor row's super-blocks, at most n_kc nsb: zero super-blocks past them; G: tensor rows per tile row, "
      "consecutive in rows, along K), or that and (tile0, pair, col_tiles): a Region.half region's block, its tiles "
      "from tile tile0 of a column block of col_tiles tiles, pair 1: row tiles in pairs sharing their tail tile "
      "(tile0 -1: none), or that and (k0, k_bytes): a K slice, the tensors' rows whole, the block's row their k_bytes "
      "from byte k0 on, zero bytes past them (k_bytes 0: none), or that and qt: a tail of qt super-blocks, the row tiles "
      "in tail-last groups of nsb / qt (0: none), or that and bias: fp32 per stacked row, into the ends of the row tiles' "
      "last tiles (None: none), or that and (digits, digit0): fp32 per stacked row, as weights in the padding columns "
      "(artlite::PackBlock). threads: 0 = one per physical core; files: (path, the caller's mapping of the "
      "whole file) of the files the tensors lie in: a tensor inside one of these mappings is read through views of the "
      "packer's own, read into the page cache ahead of the workers and unmapped tensor by tensor (the caller's mapping "
      "stays untouched), any other as the memory it is; "
      "iq1_masks: the IQ1_S grid's masks (formats.iq1.grid_masks), which IQ1_S blocks need; item_rows: rows of a work "
      "item at most (0: 2048).");

  m.def(
      "stream_copy",
      [](Array<uint8_t> out, const std::vector<std::pair<size_t, Array<const uint8_t>>>& pieces) {
        for (const auto& [offset, bytes] : pieces)
          if (offset > out.shape(0) || bytes.shape(0) > out.shape(0) - offset)
            throw artlite::Error(std::format("stream_copy: {} bytes at offset {} of {}", bytes.shape(0), offset,
                                             out.shape(0)));
        nb::gil_scoped_release release_gil;
        for (const auto& [offset, bytes] : pieces)
          artlite::memory::stream_copy(out.data() + offset, bytes.data(), bytes.shape(0));
        _mm_sfence();
      },
      "out"_a.noconvert(), "pieces"_a.noconvert(),
      "Copy pieces (offset, bytes: uint8) into out at their offsets, straight into DRAM (artlite::memory::stream_copy), "
      "then an sfence: a device reads them with no flush.");

  m.def(
      "dit_panels",
      [](Array<const float, 2> x, Array<uint8_t> out, size_t pitch, bool lo, bool channels_first, bool bf16) {
        const size_t T = x.shape(channels_first ? 1 : 0), C = x.shape(channels_first ? 0 : 1);
        const size_t kb = (lo ? 2 : 1) * C / 8 * 144;
        if (C % 16 || pitch < kb || (T && (T - 1) / 16 * pitch + kb > out.shape(0)) || T >= (size_t(1) << 31) / 16)
          throw artlite::Error(std::format("dit_panels: {} x {} rows{} at a band pitch of {} into {} bytes", T, C,
                                           lo ? " (hi + lo)" : "", pitch, out.shape(0)));
        nb::gil_scoped_release release_gil;
        artlite::dit_panels({x.data(), int64_t(T), int64_t(C), channels_first, bf16}, out.data(), pitch, lo);
      },
      "x"_a, "out"_a.noconvert(), "pitch"_a, "lo"_a = false, "channels_first"_a = false, "bf16"_a = false,
      "The DiT GEMM's A panels (artlite.dit.gemm.panels: bit for bit) of x (T, C) fp32 (channels_first: (C, T); C a "
      "multiple of 16; bf16: its values rounded to bf16 first) into out (bytes), a band pitch bytes apart; lo: of "
      "[x | x - bfp16(x)] (2 C channels); only the T tokens' blocks are written (artlite::dit_panels).");

  m.def(
      "lora_merge",
      [](Array<uint16_t, 2> out, Array<const uint16_t, 2> w,
         const std::vector<std::tuple<Array<const float, 2>, Array<const float, 2>, float>>& pairs, uint32_t seed,
         unsigned threads, std::optional<Array<const float, 2>> dense) {
        const size_t R = w.shape(0), C = w.shape(1);
        if (out.shape(0) != R || out.shape(1) != C)
          throw artlite::Error(std::format("lora_merge: {} x {} weights into {} x {}", R, C, out.shape(0), out.shape(1)));
        std::vector<artlite::LoraPair> ps;
        for (const auto& [up, down, scale] : pairs) {
          if (up.shape(0) != R || down.shape(1) != C || up.shape(1) != down.shape(0))
            throw artlite::Error(std::format("lora_merge: a pair of up {} x {} and down {} x {} for {} x {} weights",
                                             up.shape(0), up.shape(1), down.shape(0), down.shape(1), R, C));
          ps.push_back({up.data(), down.data(), int64_t(up.shape(1)), scale});
        }
        if (dense && (dense->shape(0) != R || dense->shape(1) != C))
          throw artlite::Error(std::format("lora_merge: a dense change of {} x {} for {} x {} weights", dense->shape(0),
                                           dense->shape(1), R, C));
        nb::gil_scoped_release release_gil;
        artlite::lora_merge(out.data(), w.data(), int64_t(R), int64_t(C), ps, seed, threads,
                            dense ? dense->data() : nullptr);
      },
      "out"_a.noconvert(), "w"_a.noconvert(), "pairs"_a, "seed"_a, "threads"_a = 0,
      "dense"_a.none() = nb::none(),
      "The bf16 weights w (R, C) (uint16 words; C a multiple of 16) with LoRAs' pairs (up (R, rank), down (rank, C) fp32, "
      "scale) and a dense change (R, C) fp32 merged for bfp16 weights into out (R, C): w's own bfp16 values plus the "
      "change rounded at random to their grid, exact in the packers' blocks (artlite::lora_merge).");

  m.def(
      "row_panels",
      [](Array<const float, 2> x, Array<uint8_t> out) {
        const size_t T = x.shape(0), C = x.shape(1);
        if (C % 16 || (T + 7) / 8 * (C / 8 * 72) > out.shape(0) || T >= (size_t(1) << 31) / 16)
          throw artlite::Error(std::format("row_panels: {} x {} rows into {} bytes", T, C, out.shape(0)));
        nb::gil_scoped_release release_gil;
        artlite::row_panels({x.data(), int64_t(T), int64_t(C), false, false}, out.data());
      },
      "x"_a, "out"_a.noconvert(),
      "The prefill GEMMs' A panels (the tests' to_panels: bit for bit) of x (T, C) fp32 (C a multiple of 16) into out "
      "(bytes: [T / 8][C / 8][8][9 B]); only the T tokens' blocks are written (artlite::row_panels).");

  m.def(
      "tap_mix",
      [](Array<const uint16_t, 2> x, const std::vector<Array<const float, 2>>& states, Array<const float> norm,
         float eps, Array<const float, 2> alpha, Array<uint16_t, 3> out, Array<const int64_t> rows,
         Array<float, 3> kept, unsigned threads) {
        const size_t n = x.shape(0), H = x.shape(1), k = states.size(), L = alpha.shape(0);
        std::vector<const float*> ps;
        for (const auto& s : states) {
          if (s.shape(0) != n || s.shape(1) != H) throw artlite::Error("tap_mix: a state of x's shape per tap");
          ps.push_back(s.data());
        }
        if (!n || H % 32 || norm.shape(0) != H || alpha.shape(1) != k + 1 || out.shape(0) != L || out.shape(1) < n ||
            out.shape(2) != H || kept.shape(0) != rows.shape(0) || kept.shape(1) != k + 1 || kept.shape(2) != H)
          throw artlite::Error(std::format("tap_mix: {} x {} rows (H a multiple of 32) of {} states into {} mixes", n,
                                           H, k, L));
        if (reinterpret_cast<uintptr_t>(out.data()) % 64) throw artlite::Error("tap_mix: out at a 64-byte boundary");
        for (size_t r = 0; r < rows.shape(0); r++)
          if (rows.data()[r] < 0 || size_t(rows.data()[r]) >= n)
            throw artlite::Error(std::format("tap_mix: row {} of {}", rows.data()[r], n));
        nb::gil_scoped_release release_gil;
        artlite::tap_mix({x.data(), ps, norm.data(), eps, H}, alpha.data(), L, n, out.shape(1), out.data(),
                         {rows.data(), rows.shape(0)}, kept.data(), threads);
      },
      "x"_a.noconvert(), "states"_a, "norm"_a, "eps"_a, "alpha"_a, "out"_a.noconvert(), "rows"_a, "kept"_a.noconvert(),
      "threads"_a = 0,
      "A drafter's mixes of a chunk's taps: the last state x (n, H) (bf16 words; H a multiple of 32) RMS-normed (eps) "
      "and scaled by norm, then per mix l of alpha (L, k + 1) its alpha[l, k] of that plus alpha[l, j] of the states "
      "(n, H) fp32 in order into out[l, :n] (L, pitch, H) bf16 words, written to DRAM (no flush needed), and rows "
      "``rows`` of the states and the normed x into kept (rows, k + 1, H); numpy's arithmetic bit for bit "
      "(artlite::tap_mix).");

  m.def(
      "awq_rows",
      [](Array<uint8_t, 2> out, Array<const int32_t, 2> qweight, Array<const int32_t, 2> qzeros,
         Array<const uint16_t, 2> scales, int group, std::optional<Array<const int32_t>> chan,
         std::optional<Array<const int64_t>> rows_of, std::optional<Array<const int64_t>> groups_of,
         std::optional<Array<const int32_t, 2>> qweight_hi, std::optional<Array<const int32_t, 2>> qzeros_hi,
         unsigned threads) {
        artlite::AwqSource s;
        s.qweight = qweight.data();
        s.qzeros = qzeros.data();
        s.scales = scales.data();
        s.K = static_cast<int64_t>(qweight.shape(0));
        s.N = static_cast<int64_t>(qweight.shape(1)) * 8;
        s.group = group;
        const int64_t G = group > 0 ? s.K / group : 0;
        const int64_t n = rows_of ? static_cast<int64_t>(rows_of->shape(0)) : s.N;
        if (qzeros.shape(0) != size_t(G) || qzeros.shape(1) != qweight.shape(1) || scales.shape(0) != size_t(G) ||
            scales.shape(1) != size_t(s.N) || (chan && chan->shape(0) != size_t(s.K)) ||
            (groups_of && groups_of->shape(0) != size_t(G)) || out.shape(0) != size_t(n) ||
            out.shape(1) != size_t(s.K / 256) * (qweight_hi ? artlite::kAwq5BlockBytes : artlite::kAwqBlockBytes) ||
            !qweight_hi != !qzeros_hi ||
            (qweight_hi && (qweight_hi->shape(0) != size_t(s.K) || qweight_hi->shape(1) != size_t(s.N / 32) ||
                            qzeros_hi->shape(0) != size_t(G) || qzeros_hi->shape(1) != size_t(s.N / 32))))
          throw artlite::Error("awq_rows: inconsistent shapes");
        if (qweight_hi) {
          s.qweight_hi = qweight_hi->data();
          s.qzeros_hi = qzeros_hi->data();
        }
        if (chan) s.chan = chan->data();
        if (rows_of) {
          s.rows_of = rows_of->data();
          s.n_rows = n;
          for (int64_t i = 0; i < n; i++)
            if (s.rows_of[i] < 0 || s.rows_of[i] >= s.N) throw artlite::Error("awq_rows: a row outside the linear");
        }
        if (groups_of) {
          s.groups_of = groups_of->data();
          for (int64_t i = 0; i < G; i++)
            if (s.groups_of[i] < 0 || s.groups_of[i] >= G) throw artlite::Error("awq_rows: a group outside the linear");
        }
        if (chan)
          for (int64_t i = 0; i < s.K; i++)
            if (s.chan[i] < 0 || s.chan[i] >= group) throw artlite::Error("awq_rows: a channel outside its group");
        nb::gil_scoped_release release_gil;
        artlite::awq_rows(out.data(), s, threads);
      },
      "out"_a.noconvert(), "qweight"_a.noconvert(), "qzeros"_a.noconvert(), "scales"_a.noconvert(), "group"_a,
      "chan"_a = nb::none(), "rows_of"_a = nb::none(), "groups_of"_a = nb::none(),
      "qweight_hi"_a.noconvert() = nb::none(), "qzeros_hi"_a.noconvert() = nb::none(), "threads"_a = 0,
      "An AWQ linear (artlite.paro.ParoTensor: qweight (K, N / 8) int32, qzeros (K / group, N / 8) int32, scales "
      "(K / group, N) fp16 bits; int5: qweight_hi (K, N / 32), qzeros_hi (K / group, N / 32) int32, the fifth bits) as "
      "rows of P4_128 blocks (int5: P5_128; artlite::awq_rows) into out (rows, K / 256 * 144, or 176): its rows "
      "(rows_of: the columns of these rows), groups (groups_of) and each group's channels (chan: K group-local "
      "indices, the storage order of the rows' codes) in another order; threads: 0 = one per physical core.");

  m.def(
      "paro_rounds",
      [](Array<const int64_t, 3> pairs, Array<const double, 3> cs, Array<const double, 3> sn, Array<double, 2> d,
         Array<uint8_t, 3> partner, Array<double, 3> coef, Array<int64_t, 2> pos, Array<int64_t, 2> origin) {
        const size_t R = pairs.shape(0), G = pairs.shape(1), g = pairs.shape(2);
        if (g % 2 || g > 256 || cs.shape(0) != R || cs.shape(1) != G || cs.shape(2) != g / 2 || sn.shape(0) != R ||
            sn.shape(1) != G || sn.shape(2) != g / 2 || d.shape(0) != G || d.shape(1) != g || partner.shape(0) != R ||
            partner.shape(1) != G || partner.shape(2) != g || coef.shape(0) != R || coef.shape(1) != G ||
            coef.shape(2) != g || pos.shape(0) != G || pos.shape(1) != g || origin.shape(0) != G || origin.shape(1) != g)
          throw artlite::Error("paro_rounds: inconsistent shapes");
        const int64_t* p = pairs.data();
        for (size_t i = 0; i < R * G * g; i++)
          if (p[i] < 0 || p[i] >= int64_t(g)) throw artlite::Error("paro_rounds: a channel outside its group");
        nb::gil_scoped_release release_gil;
        artlite::paro_rounds(int(R), int(G), int(g), p, cs.data(), sn.data(), d.data(), partner.data(), coef.data(),
                             pos.data(), origin.data());
      },
      "pairs"_a, "cs"_a, "sn"_a, "d"_a.noconvert(), "partner"_a.noconvert(), "coef"_a.noconvert(),
      "pos"_a.noconvert(), "origin"_a.noconvert(),
      "A rotation's tan form (artlite.paro.Rotation._rounds; artlite::paro_rounds): pairs (rounds, groups, group) int64 "
      "group-local, cs / sn (rounds, groups, group / 2) the angles' cosines and sines, d (groups, group) the initial "
      "scales (the final ones per channel on return); out: partner (rounds, groups, group) uint8, coef (rounds, groups, "
      "group) fp64 per storage position, pos (groups, group) each channel's final storage position, origin (groups, "
      "group) the channel whose initial scale each channel's carries.");

  m.def(
      "pack_slots",
      [](const std::vector<Array<uint8_t>>& dsts, const nb::typed<nb::list, nb::tuple>& tensors,
         Array<const int64_t, 2> jobs, Array<const int64_t, 2> parts, Array<const float> scales,
         Array<const int32_t> rows, Array<const float> rscales, Array<const int32_t, 2> runs, const Files& files,
         unsigned threads) {
        using Raw = Array<const uint8_t, 2>;
        std::vector<std::pair<uint8_t*, size_t>> out;
        out.reserve(dsts.size());
        for (const auto& a : dsts) out.emplace_back(a.data(), a.shape(0));
        std::vector<artlite::pack::MappedFile> fs;
        fs.reserve(files.size());
        for (const auto& [path, map] : files) fs.push_back({path, map.data(), map.shape(0)});
        std::vector<artlite::SlotTensor> ts;
        for (nb::handle h : tensors) {
          auto t = nb::cast<nb::tuple>(h);
          if (t.size() != 5) throw artlite::Error("pack_slots: a tensor is (type, raw, rows, cols, file)");
          const std::string type = nb::cast<std::string>(t[0]);
          artlite::SlotTensor x{};
          x.type = artlite::slot_source(type);
          x.rows = nb::cast<int64_t>(t[2]);
          x.cols = nb::cast<int64_t>(t[3]);
          x.file = nb::cast<int>(t[4]);
          const size_t rb = artlite::slot_row_bytes(x.type, x.cols);
          if (x.rows <= 0 || x.cols <= 0 || x.cols >= (int64_t(1) << 31) ||
              (x.type == artlite::SlotSource::Q8_0 && x.cols % 32) || x.file < -1 || x.file >= int(fs.size()))
            throw artlite::Error(std::format("pack_slots: tensor {}: {} x {} {}, file {}", ts.size(), x.rows, x.cols,
                                             type, x.file));
          if (x.type != artlite::SlotSource::EYE) {
            auto raw = nb::cast<Raw>(t[1], false);
            if (raw.shape(0) != size_t(x.rows) || raw.shape(1) != rb)
              throw artlite::Error(std::format("pack_slots: tensor {}: raw ({}, {}) for {} x {} {}", ts.size(),
                                               raw.shape(0), raw.shape(1), x.rows, x.cols, type));
            x.data = raw.data();
          }
          x.row_bytes = rb;
          ts.push_back(x);
        }
        if (parts.shape(1) != 4 || scales.shape(0) != parts.shape(0) || runs.shape(1) != 4 || jobs.shape(1) != 9 ||
            rscales.shape(0) != rows.shape(0))
          throw artlite::Error("pack_slots: jobs (J, 9), parts (P, 4), scales (P,), rscales as rows, runs (R, 4)");
        std::vector<artlite::SlotPart> ps;
        for (size_t i = 0; i < parts.shape(0); i++) {
          const int64_t* p = parts.data() + 4 * i;
          if (p[1] < 0 || p[2] < 0 || p[3] < 0 || size_t(p[2] + p[3]) > runs.shape(0))
            throw artlite::Error(std::format("pack_slots: part {}: rows from {}, runs {} + {} of {}", i, p[1], p[2], p[3],
                                             runs.shape(0)));
          ps.push_back({static_cast<int>(p[0]), scales.data()[i], rows.data() + p[1], rscales.data() + p[1],
                        runs.data() + 4 * p[2], static_cast<int>(p[3])});
        }
        std::vector<artlite::SlotJob> js;
        for (size_t i = 0; i < jobs.shape(0); i++) {
          const int64_t* j = jobs.data() + 9 * i;
          if (j[7] <= 0 || j[7] % 16 || j[7] > artlite::kMaxPassRows || j[8] < 0 || (j[8] && j[8] < j[3]) || j[2] < 0 ||
              j[3] < 0)
            throw artlite::Error(std::format("pack_slots: job {}: {} passes of {} rows, {} k-tiles, stride {}", i, j[2],
                                             j[7], j[3], j[8]));
          const size_t bytes = artlite::slot_job_bytes(size_t(j[2]), size_t(j[3]), int(j[7]), size_t(j[8]));
          if (j[0] < 0 || size_t(j[0]) >= out.size() || j[1] < 0 || size_t(j[1]) + bytes > out[j[0]].second ||
              j[5] < 0 || j[6] < 0 || size_t(j[5] + j[6]) > ps.size())
            throw artlite::Error(std::format("pack_slots: job {}: {} B at {} of buffer {} ({} buffers), parts {} + {}",
                                             i, bytes, j[1], j[0], out.size(), j[5], j[6]));
          for (int64_t k = j[5]; k < j[5] + j[6]; k++)
            if (parts.data()[4 * k + 1] + j[2] * j[7] > int64_t(rows.shape(0)))
              throw artlite::Error(std::format("pack_slots: job {}: part {}: rows past the {} given", i, k, rows.shape(0)));
          js.push_back({out[j[0]].first + j[1], static_cast<int>(j[2]), static_cast<int>(j[3]), j[4] != 0,
                        static_cast<int>(j[5]), static_cast<int>(j[6]), static_cast<int>(j[7]), static_cast<int>(j[8])});
        }
        nb::gil_scoped_release release_gil;
        artlite::pack_slots(ts, ps, js, fs, threads);
      },
      "dsts"_a.noconvert(), "tensors"_a, "jobs"_a, "parts"_a, "scales"_a, "rows"_a, "rscales"_a, "runs"_a,
      "files"_a.noconvert() = Files(), "threads"_a = 0,
      "Pack the overlays' weight images (artlite::pack_slots, artlite.vision.weights, artlite.dit.gemm): tensors (type "
      "\"F32\", \"F16\", \"BF16\", \"Q8_0\" or \"EYE\", raw (rows, row bytes) uint8 or None for EYE, rows, cols, file: an "
      "index into files or -1), jobs (J, 9) int64 [dst buffer, byte offset, passes, k-tiles, hilo, first part, parts, a "
      "pass's rows (80 vision, 128 DiT), slots from a pass to the next (0: its k-tiles)], parts "
      "(P, 4) int64 [tensor, first of its passes x rows in rows (-1: a zero row) and rscales, first run, runs], "
      "scales (P,), rscales (as rows) float32: each row's own factor (times the part's scale in fp32), runs (R, 4) "
      "int32 [first column, columns, source column, stride]; files: (path, the caller's mapping of the whole file): their "
      "tensors through views of the packer's own, as pack_tiles; threads: 0 = one per physical core.");
}

}  // namespace artlite::bindings
