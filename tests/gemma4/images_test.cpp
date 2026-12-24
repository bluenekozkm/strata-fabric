// tests/gemma4/images_test.cpp - the pictures' strata-vision parsing (include/strata/gemma4/images.hpp):
// hand-made SVE1 files, no GPU, no model load.
//
//   * a request's pictures lay over the prompt's cell runs by index: text cells map to -1, the j-th
//     cell token takes row j - one image, two images back to back (one long run), two images with
//     text between them, and rows of different widths per record;
//   * the values survive the file untouched (the engine copies them over the token embeddings as-is);
//   * the refusals: a missing file, a bad magic, a wrong n_embd, a short record, an empty file, and
//     the count mismatches both ways (the prompt has more cells than rows and fewer).
#include "strata/gemma4/images.hpp"

#include <unistd.h>

#include <array>
#include <cstdio>
#include <filesystem>
#include <initializer_list>
#include <string>
#include <vector>

namespace gemma4 = strata::gemma4;   // the family's contract

namespace fs = std::filesystem;

namespace {
int g_fail = 0;
void check(bool ok, const std::string& what) {
    std::printf("  %-96s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

struct TempFile {
    fs::path path;
    TempFile() { path = fs::temp_directory_path() / ("strata_gemma4_images_test_" + std::to_string(::getpid()) + ".sve"); }
    ~TempFile() { std::error_code ec; fs::remove(path, ec); }
};

/// Writes one or more records: each {n, nx, ny}, the record's n * n_embd floats filled with a
/// marker (rec * 1000 + the flat index) so a wrong order or offset shows up in the values.
/// Returns the file's path.
fs::path write_file(const TempFile& tf, int64_t n_embd, std::initializer_list<std::array<int64_t, 3>> recs) {
    std::FILE* f = std::fopen(tf.path.c_str(), "wb");
    int rec = 0;
    for (const auto& r : recs) {
        const int32_t hdr[5] = {0x31455653, (int32_t) r[0], (int32_t) r[1], (int32_t) r[2], (int32_t) n_embd};
        std::fwrite(hdr, sizeof hdr, 1, f);
        for (int64_t i = 0; i < r[0] * n_embd; ++i) {
            const float v = (float) (rec * 1000 + i);
            std::fwrite(&v, sizeof v, 1, f);
        }
        ++rec;
    }
    std::fclose(f);
    return tf.path;
}

const int32_t kCell = 258880;   // <|image|>, gemma4's picture cell (the engine's kImageCell)

}  // namespace

int main() {
    TempFile tf;
    const int64_t E = 2;   // the rows' width: small enough to check every value

    // one image: 3 cells in the middle of the prompt, text around them
    {
        write_file(tf, E, {{3, 3, 1}});   // n=3, a 3x1 grid
        const std::vector<int32_t> ids = {7, kCell, kCell, kCell, 9};
        gemma4::Images imgs;
        const std::string ve = gemma4::read_images(tf.path.string(), ids, kCell, E, imgs);
        check(ve.empty(), "one image: no error (" + ve + ")");
        check(imgs.n_rows == 3 && imgs.n_images == 1 && imgs.n_embd == E, "one image: the counts");
        check(imgs.cell_row == std::vector<int32_t>({-1, 0, 1, 2, -1}), "one image: the cell map");
        check(imgs.rows == std::vector<float>({0.f, 1.f, 2.f, 3.f, 4.f, 5.f}), "one image: the rows' values");
    }

    // two images back to back: one long run of 5 cells over two records (3 + 2 rows)
    {
        write_file(tf, E, {{3, 3, 1}, {2, 2, 1}});
        const std::vector<int32_t> ids = {kCell, kCell, kCell, kCell, kCell};
        gemma4::Images imgs;
        const std::string ve = gemma4::read_images(tf.path.string(), ids, kCell, E, imgs);
        check(ve.empty(), "back to back: no error (" + ve + ")");
        check(imgs.n_images == 2 && imgs.n_rows == 5, "back to back: the counts");
        check(imgs.cell_row == std::vector<int32_t>({0, 1, 2, 3, 4}), "back to back: the cell map");
        check(imgs.rows == std::vector<float>({0.f, 1.f, 2.f, 3.f, 4.f, 5.f, 1000.f, 1001.f, 1002.f, 1003.f}),
              "back to back: the rows' values");
    }

    // two images with text between them: the runs are separate, the map still by index
    {
        write_file(tf, E, {{2, 2, 1}, {3, 3, 1}});
        const std::vector<int32_t> ids = {kCell, kCell, 5, kCell, kCell, kCell, 6};
        gemma4::Images imgs;
        const std::string ve = gemma4::read_images(tf.path.string(), ids, kCell, E, imgs);
        check(ve.empty(), "text between: no error (" + ve + ")");
        check(imgs.cell_row == std::vector<int32_t>({0, 1, -1, 2, 3, 4, -1}), "text between: the cell map");
    }

    // the refusals
    {
        const std::vector<int32_t> ids = {kCell, kCell, kCell};   // 3 cells
        write_file(tf, E, {{2, 2, 1}});                               // 2 rows
        gemma4::Images imgs;
        check(!gemma4::read_images(tf.path.string(), ids, kCell, E, imgs).empty(), "fewer rows than cells: refused");
        write_file(tf, E, {{4, 4, 1}});                               // 4 rows
        check(!gemma4::read_images(tf.path.string(), ids, kCell, E, imgs).empty(), "fewer cells than rows: refused");
    }
    {
        write_file(tf, 3, {{2, 2, 1}});                               // the rows' width is not the model's
        const std::vector<int32_t> ids = {kCell, kCell};
        gemma4::Images imgs;
        check(!gemma4::read_images(tf.path.string(), ids, kCell, E, imgs).empty(), "a wrong n_embd: refused");
    }
    {
        // a bad magic: 'SVE2'
        std::FILE* f = std::fopen(tf.path.c_str(), "wb");
        const int32_t hdr[5] = {0x32455653, 2, 2, 1, (int32_t) E};
        std::fwrite(hdr, sizeof hdr, 1, f);
        std::fclose(f);
        gemma4::Images imgs;
        check(!gemma4::read_images(tf.path.string(), {kCell, kCell}, kCell, E, imgs).empty(), "a bad magic: refused");
    }
    {
        // a short record: the header promises 4 rows, the file holds 2
        std::FILE* f = std::fopen(tf.path.c_str(), "wb");
        const int32_t hdr[5] = {0x31455653, 4, 4, 1, (int32_t) E};
        std::fwrite(hdr, sizeof hdr, 1, f);
        const float v[4] = {0.f, 1.f, 2.f, 3.f};
        std::fwrite(v, sizeof v, 1, f);
        std::fclose(f);
        gemma4::Images imgs;
        check(!gemma4::read_images(tf.path.string(), {kCell, kCell, kCell, kCell}, kCell, E, imgs).empty(),
              "a short record: refused");
    }
    {
        // a header promising more rows than any file could hold (a corrupt count): refused as a short
        // record, not a resize that throws
        std::FILE* f = std::fopen(tf.path.c_str(), "wb");
        const int32_t hdr[5] = {0x31455653, 0x40000000, 2, 1, (int32_t) E};
        std::fwrite(hdr, sizeof hdr, 1, f);
        std::fclose(f);
        gemma4::Images imgs;
        check(!gemma4::read_images(tf.path.string(), {kCell}, kCell, E, imgs).empty(),
              "a header more rows than the file could hold: refused");
    }
    {
        // an empty file
        std::FILE* f = std::fopen(tf.path.c_str(), "wb");
        std::fclose(f);
        gemma4::Images imgs;
        check(!gemma4::read_images(tf.path.string(), {kCell}, kCell, E, imgs).empty(), "an empty file: refused");
    }
    {
        gemma4::Images imgs;
        check(!gemma4::read_images("/nonexistent/strata-images.sve", {kCell}, kCell, E, imgs).empty(),
              "a missing file: refused");
    }

    std::printf("gemma4_images_test: %s\n", g_fail ? "FAIL" : "PASS");
    return g_fail ? 1 : 0;
}
