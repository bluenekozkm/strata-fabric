// include/strata/gemma4/images.hpp - a request's pictures: the encoder's rows and the map from the
// prompt's image cells to them.  Host-side only (no CUDA): tests/gemma4/images_test.cpp pins the
// parsing against hand-made strata-vision files.
#pragma once

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace strata::gemma4 {

/// One request's pictures: the encoder's rows in prompt order and, per prompt cell, the row that
/// replaces its embedding (-1: a text cell).  A strata-vision file (serve/server.py's Vision, the
/// engine's GENI reader) is one or more records: int32 'SVE1', n, nx, ny, n_embd, then n x n_embd
/// floats, in prompt order.  nx/ny are the picture's grid for models whose decoder places image
/// cells on a 2-D rope; gemma4's rope is 1-D (the cells take the prompt's sequential positions),
/// so the map is by index alone and the grid is unused.
struct Images {
    std::vector<float> rows;        ///< [n_rows * n_embd], prompt order
    std::vector<int32_t> cell_row;  ///< per prompt cell: its row in rows, or -1 (a text cell)
    int64_t n_rows = 0;             ///< rows.size() / n_embd
    int64_t n_images = 0;           ///< the file's record count
    int64_t n_embd = 0;             ///< the rows' width (the file's, checked against the model's)
};

/// Reads the file and lays the pictures over the prompt's cell_token runs: the server writes each
/// picture's run of cell tokens (the template's marker, expanded to the encoder's row count), so
/// the cell with index j in the prompt takes row j - two pictures back to back are one long run and
/// still map correctly (the rows are in prompt order).  "" or the error.
inline std::string read_images(const std::string& path, const std::vector<int32_t>& ids, int32_t cell_token,
                               int64_t n_embd, Images& out) {
    out = Images{};
    out.n_embd = n_embd;
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return "cannot open " + path;
    std::string ve;
    int64_t n_images = 0;
    std::fseek(f, 0, SEEK_END);
    const long long file_bytes = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    while (ve.empty()) {
        int32_t hdr[5];
        const size_t got = std::fread(hdr, sizeof(int32_t), 5, f);
        if (got == 0) break;
        if (got != 5 || hdr[0] != 0x31455653 /* 'SVE1' */ || hdr[1] < 1 || hdr[2] < 1 || hdr[3] < 1 ||
            hdr[4] != (int32_t) n_embd) {
            ve = "bad embeddings file (expected strata-vision records of width " +
                 std::to_string((long long) n_embd) + ")";
            break;
        }
        const size_t off = out.rows.size(), cnt = (size_t) hdr[1] * (size_t) hdr[4];
        // the record's bytes have to be in the file before the resize: a corrupt or huge header
        // promises rows the file cannot hold, and resize() would throw (bad_alloc) instead of the
        // refusal below
        const long long here = std::ftell(f);
        if (cnt > (size_t) (file_bytes - here) / sizeof(float)) { ve = "short embeddings file"; break; }
        out.rows.resize(off + cnt);
        if (std::fread(out.rows.data() + off, sizeof(float), cnt, f) != cnt) { ve = "short embeddings file"; break; }
        ++n_images;
    }
    std::fclose(f);
    if (!ve.empty()) return ve;
    if (n_images == 0) return "the embeddings file holds no pictures";

    int64_t cells = 0;
    for (int32_t t : ids) cells += t == cell_token;
    out.n_rows = (int64_t) out.rows.size() / (size_t) n_embd;
    out.n_images = n_images;
    if (cells != out.n_rows)
        return "the prompt has " + std::to_string((long long) cells) + " image cells but the file has " +
               std::to_string((long long) out.n_rows) + " rows";
    out.cell_row.assign((size_t) ids.size(), -1);
    int64_t j = 0;
    for (size_t i = 0; i < ids.size(); ++i)
        if (ids[i] == cell_token) out.cell_row[i] = (int32_t) j++;
    return "";
}

}  // namespace strata::gemma4