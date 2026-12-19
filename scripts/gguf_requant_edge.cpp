// Surgical GGUF Edge Re-Quantizer for KickPi K2B (uses WarpGrid's gguf_loader.hpp directly).
// Preserves all GGUF metadata, tokenizer, alignment, and 1D/norm/PLE-table tensors byte-for-byte,
// while re-quantizing large active decode weights (FFN -> Q2_K, Q8_0/Q6_K LM head -> Q4_0).
//
// Build: g++ -O3 -std=c++20 -pthread -I../warpgrid/src scripts/gguf_requant_edge.cpp -o /tmp/gguf_requant_edge
// Usage: /tmp/gguf_requant_edge <in.gguf> <out.gguf> <mode: q4_0_clean | edge_q2_ffn | edge_q2_all>

#include "gguf_loader.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

using namespace ink::gguf;

static uint64_t align_up(uint64_t v, uint64_t a) { return (v + a - 1) / a * a; }

static void wr_u32(std::ofstream& o, uint32_t v) { o.write(reinterpret_cast<const char*>(&v), 4); }
static void wr_u64(std::ofstream& o, uint64_t v) { o.write(reinterpret_cast<const char*>(&v), 8); }
static void wr_str(std::ofstream& o, const std::string& s) {
    wr_u64(o, (uint64_t)s.size());
    o.write(s.data(), (std::streamsize)s.size());
}

// Find byte offset right after KV section (start of tensor infos) in raw GGUF file.
static uint64_t find_tensor_info_offset(const std::string& path, uint64_t& n_tensors, uint64_t& n_kv) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open " + path);
    char magic[4];
    uint32_t ver = 0;
    f.read(magic, 4);
    f.read(reinterpret_cast<char*>(&ver), 4);
    f.read(reinterpret_cast<char*>(&n_tensors), 8);
    f.read(reinterpret_cast<char*>(&n_kv), 8);
    auto skip_str = [&]() { uint64_t n = 0; f.read(reinterpret_cast<char*>(&n), 8); f.seekg((std::streamoff)n, std::ios::cur); };
    std::function<void(uint32_t)> skip_val = [&](uint32_t vt) {
        static const int sz[] = {1,1,2,2,4,4,4,1,0,0,8,8,8};
        if (vt < 13 && sz[vt] > 0) { f.seekg(sz[vt], std::ios::cur); return; }
        if (vt == 8) { skip_str(); return; }
        if (vt == 9) {
            uint32_t et = 0; uint64_t cnt = 0;
            f.read(reinterpret_cast<char*>(&et), 4);
            f.read(reinterpret_cast<char*>(&cnt), 8);
            if (et < 13 && sz[et] > 0) f.seekg((std::streamoff)(sz[et] * cnt), std::ios::cur);
            else for (uint64_t i = 0; i < cnt; ++i) skip_val(et);
        }
    };
    for (uint64_t i = 0; i < n_kv; ++i) {
        skip_str();
        uint32_t vt = 0;
        f.read(reinterpret_cast<char*>(&vt), 4);
        skip_val(vt);
    }
    return (uint64_t)f.tellg();
}

static uint32_t pick_target_type(const GgufTensor& t, const std::string& mode) {
    if (t.ne[1] <= 1 || t.ne[2] != 1 || t.ne[3] != 1) return t.type;
    if (t.name.find("per_layer_token_embd") != std::string::npos) return t.type; // lookup only, never streamed
    const int64_t K = t.ne[0];
    const bool is_ffn = (t.name.find("ffn_") != std::string::npos);
    const bool is_head = (t.name == "token_embd.weight" || t.name == "output.weight");
    const bool is_attn = (t.name.find("attn_") != std::string::npos && t.name.find("norm") == std::string::npos);

    if (mode == "q4_0_clean") {
        if ((is_head || is_ffn || is_attn) && (K % 32 == 0) &&
            (t.type == GGML_Q6_K || t.type == GGML_Q8_0 || t.type == GGML_Q4_K || t.type == GGML_Q5_K || t.type == GGML_F16 || t.type == GGML_BF16)) {
            return GGML_Q4_0;
        }
        return t.type;
    }
    if (mode == "edge_q2_ffn") {
        if (is_ffn && (K % 256 == 0)) return GGML_Q2_K;
        if (is_head && (K % 32 == 0) && (t.type == GGML_Q8_0 || t.type == GGML_Q6_K || t.type == GGML_F16 || t.type == GGML_BF16)) return GGML_Q4_0;
        if (is_attn && (K % 32 == 0) && (t.type == GGML_Q6_K || t.type == GGML_Q8_0)) return GGML_Q4_0;
        return t.type;
    }
    if (mode == "edge_q2_all") {
        if ((is_ffn || is_head) && (K % 256 == 0)) return GGML_Q2_K;
        if (is_attn && (K % 32 == 0) && (t.type == GGML_Q6_K || t.type == GGML_Q8_0)) return GGML_Q4_0;
        return t.type;
    }
    throw std::runtime_error("unknown mode: " + mode);
}

int main(int argc, char** argv) {
    if (argc < 4) {
        fprintf(stderr, "Usage: %s <in.gguf> <out.gguf> <q4_0_clean|edge_q2_ffn|edge_q2_all>\n", argv[0]);
        return 2;
    }
    const std::string in_path = argv[1], out_path = argv[2], mode = argv[3];
    GgufFile g;
    g.open(in_path);

    uint64_t n_tensors = 0, n_kv = 0;
    const uint64_t header_kv_bytes = find_tensor_info_offset(in_path, n_tensors, n_kv);
    const uint64_t align = std::max<uint64_t>(32, (uint64_t)g.get_int("general.alignment", 32));

    // Preserve original tensor order from GGUF
    std::vector<const GgufTensor*> ordered;
    ordered.reserve(g.tensors().size());
    for (const auto& t : g.tensors()) ordered.push_back(&t);
    std::sort(ordered.begin(), ordered.end(), [](const GgufTensor* a, const GgufTensor* b) { return a->offset < b->offset; });

    struct Plan {
        const GgufTensor* t;
        uint32_t dst_type;
        uint64_t dst_bytes;
        uint64_t dst_off;
    };
    std::vector<Plan> plans;
    uint64_t cur_off = 0, orig_active = 0, new_active = 0;
    for (const GgufTensor* t : ordered) {
        uint32_t dt = pick_target_type(*t, mode);
        uint64_t nb = (dt == t->type) ? t->nbytes : (uint64_t)t->ne[1] * row_bytes(dt, t->ne[0]);
        cur_off = align_up(cur_off, align);
        plans.push_back({t, dt, nb, cur_off});
        cur_off += nb;
        if (t->name.find("per_layer_token_embd") == std::string::npos) {
            orig_active += t->nbytes;
            new_active += nb;
        }
    }
    fprintf(stderr, "[requant:%s] tensors=%zu | active %.1f MB -> %.1f MB (saved %.1f MB, %.1f%%)\n",
            mode.c_str(), plans.size(), orig_active / 1e6, new_active / 1e6,
            (orig_active - new_active) / 1e6, 100.0 * (1.0 - (double)new_active / (double)orig_active));

    // Copy header + KV verbatim
    std::vector<char> hdr(header_kv_bytes);
    {
        std::ifstream f(in_path, std::ios::binary);
        f.read(hdr.data(), (std::streamsize)header_kv_bytes);
    }
    std::ofstream out(out_path, std::ios::binary | std::ios::trunc);
    if (!out) throw std::runtime_error("cannot write " + out_path);
    out.write(hdr.data(), (std::streamsize)hdr.size());

    // Write updated tensor infos
    for (const auto& pl : plans) {
        wr_str(out, pl.t->name);
        wr_u32(out, pl.t->n_dims);
        for (uint32_t d = 0; d < pl.t->n_dims; ++d) wr_u64(out, (uint64_t)pl.t->ne[d]);
        wr_u32(out, pl.dst_type);
        wr_u64(out, pl.dst_off);
    }
    const uint64_t pos_after_info = (uint64_t)out.tellp();
    const uint64_t data_start = align_up(pos_after_info, align);
    std::vector<char> zeros((size_t)(data_start - pos_after_info), 0);
    if (!zeros.empty()) out.write(zeros.data(), (std::streamsize)zeros.size());

    const unsigned nthr = std::max(1u, std::min(8u, std::thread::hardware_concurrency()));
    for (const auto& pl : plans) {
        const uint64_t cur_pos = (uint64_t)out.tellp();
        const uint64_t target_pos = data_start + pl.dst_off;
        if (target_pos > cur_pos) {
            std::vector<char> pad((size_t)(target_pos - cur_pos), 0);
            out.write(pad.data(), (std::streamsize)pad.size());
        }
        const uint8_t* src_ptr = static_cast<const uint8_t*>(pl.t->data);
        if (pl.dst_type == pl.t->type) {
            out.write(reinterpret_cast<const char*>(src_ptr), (std::streamsize)pl.t->nbytes);
        } else {
            const int64_t K = pl.t->ne[0], N = pl.t->ne[1];
            const size_t src_rb = row_bytes(pl.t->type, K);
            const size_t dst_rb = row_bytes(pl.dst_type, K);
            std::vector<uint8_t> buf((size_t)N * dst_rb);
            std::vector<std::thread> workers;
            for (unsigned ti = 0; ti < nthr; ++ti) {
                workers.emplace_back([&, ti]() {
                    std::vector<float> tmp((size_t)K);
                    for (int64_t r = ti; r < N; r += nthr) {
                        dequant_row(pl.t->type, src_ptr + (size_t)r * src_rb, tmp.data(), K);
                        uint8_t* dst = buf.data() + (size_t)r * dst_rb;
                        if (pl.dst_type == GGML_Q2_K) quantize_row_q2_k(tmp.data(), dst, K);
                        else if (pl.dst_type == GGML_Q4_0) quantize_row_q4_0(tmp.data(), dst, K);
                    }
                });
            }
            for (auto& th : workers) th.join();
            out.write(reinterpret_cast<const char*>(buf.data()), (std::streamsize)buf.size());
        }
    }
    out.flush();
    fprintf(stderr, "[requant:%s] WROTE %s (%.1f MB)\n", mode.c_str(), out_path.c_str(), (double)out.tellp() / 1e6);
    return 0;
}
