// include/strata/artifact/sfarbic.hpp - sfarbic v1: the whole model in ONE file (tools/sfarbic.py).
//
// The format (PLAN .omc/sfarbic/PLAN.md, tools/sfarbic.py's header comment): a 4096-byte header -
// magic "SFARBIC\0", u32 version=1, u32 flags (bit0: has_hadamard), u32 n_sections, u32 pad, then the
// section table at offset 24 (24 B per entry: u32 tag, u32 reserved, u64 offset, u64 size), u64 file_size
// at 4024, a 64-byte hex fingerprint at 4032 - then six sections, each starting at a 4096-aligned offset:
//
//   TAG_NATIVE  (1) a complete self-contained GGUF v3 (the source KV minus split.*, plus the sfarbic.* keys)
//   TAG_INDEX   (2) index.txt text, byte-compatible with the pack's index (v3 rows)
//   TAG_DENSE   (3) the dense.bin arena
//   TAG_EXPERTS (4) the experts.bin arena, byte-identical to it
//   TAG_TABLE   (5) native_experts.txt text; with flags bit0, a u64 length and the hadamard.txt text follow
//   TAG_TOKEN   (6) the tokenizer files as length-prefixed blobs (the engine has no tokenizer; serve/ reads it)
//
// ONE MMAP OF THE FILE SERVES EVERYTHING: the native loaders read TAG_NATIVE as a GGUF (registered under the
// file's path in gguf_reader's range registry), the dense loader reads TAG_DENSE, the expert arena reads
// TAG_EXPERTS at its absolute offset, the expert table and the index are text.  No temp files, no second copy.
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(_WIN32)
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace strata::artifact {

// The section tags and the one flag (tools/sfarbic.py).
inline constexpr uint32_t kSfarbicTagNative = 1;
inline constexpr uint32_t kSfarbicTagIndex = 2;
inline constexpr uint32_t kSfarbicTagDense = 3;
inline constexpr uint32_t kSfarbicTagExperts = 4;
inline constexpr uint32_t kSfarbicTagTable = 5;
inline constexpr uint32_t kSfarbicTagToken = 6;
inline constexpr uint32_t kSfarbicFlagHadamard = 1;
inline constexpr uint32_t kSfarbicVersion = 1;
inline constexpr uint64_t kSfarbicFileSizeOff = 4024;
inline constexpr uint64_t kSfarbicFingerprintOff = 4032;

inline constexpr const char* sfarbic_tag_name(uint32_t tag) {
    switch (tag) {
        case kSfarbicTagNative: return "NATIVE";
        case kSfarbicTagIndex: return "INDEX";
        case kSfarbicTagDense: return "DENSE";
        case kSfarbicTagExperts: return "EXPERTS";
        case kSfarbicTagTable: return "TABLE";
        case kSfarbicTagToken: return "TOKEN";
        default: return "?";
    }
}

struct SfarbicSection {
    uint32_t tag = 0;
    uint64_t off = 0, size = 0;
};

/// The file mapped once, the header parsed; every section is a (pointer, length) INTO THAT MAPPING.  Owns
/// the mapping until close(); a GgufFile over the TAG_NATIVE range registers the file's path (see
/// gguf_reader.hpp's range registry), so the native loaders - which take paths - read the range.
struct SfarbicFile {
    const uint8_t* base = nullptr;   ///< the mapping's start (offset 0 of the file)
    uint64_t file_size = 0;          ///< the header's file_size, checked against the file's own size
    uint32_t version = 0, flags = 0;
    std::string fingerprint;         ///< the header's 64 hex chars (the reuse check's hash)
    std::vector<SfarbicSection> sections;
#if defined(_WIN32)
    void* file = nullptr;
    void* mapping = nullptr;
#else
    int fd = -1;
    size_t mapped_bytes = 0;         ///< what close() munmaps (the whole file)
#endif

    bool open(const std::string& path, std::string& err);
    void close();
    const SfarbicSection* find(uint32_t tag) const {
        for (const SfarbicSection& s : sections)
            if (s.tag == tag) return &s;
        return nullptr;
    }
    const uint8_t* section(uint32_t tag) const {
        const SfarbicSection* s = find(tag);
        return s != nullptr ? base + s->off : nullptr;
    }
    uint64_t section_size(uint32_t tag) const {
        const SfarbicSection* s = find(tag);
        return s != nullptr ? s->size : 0;
    }
    /// A text section's bytes (TAG_INDEX, TAG_TABLE); empty when the section is absent.
    std::string section_text(uint32_t tag) const {
        const uint8_t* p = section(tag);
        const uint64_t n = section_size(tag);
        return p != nullptr && n > 0 ? std::string((const char*) p, (size_t) n) : std::string();
    }
};

inline void SfarbicFile::close() {
#if defined(_WIN32)
    if (base != nullptr) UnmapViewOfFile((LPCVOID) base);
    if (mapping != nullptr) CloseHandle((HANDLE) mapping);
    if (file != nullptr) CloseHandle((HANDLE) file);
    mapping = nullptr;
    file = nullptr;
#else
    if (base != nullptr) munmap((void*) base, mapped_bytes);
    if (fd >= 0) ::close(fd);
    fd = -1;
    mapped_bytes = 0;
#endif
    base = nullptr;
    sections.clear();
}

inline bool SfarbicFile::open(const std::string& path, std::string& err) {
    close();
#if defined(_WIN32)
    const int wide = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, nullptr, 0);
    std::vector<wchar_t> wpath((size_t) (wide > 0 ? wide : 1));
    if (wide > 0) MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, wpath.data(), wide);
    file = CreateFileW(wpath.data(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (file == INVALID_HANDLE_VALUE) { err = "cannot open " + path; return false; }
    LARGE_INTEGER sz{};
    if (!GetFileSizeEx((HANDLE) file, &sz)) { CloseHandle((HANDLE) file); file = nullptr; err = "cannot size " + path; return false; }
    file_size = (uint64_t) sz.QuadPart;
    mapping = CreateFileMappingW((HANDLE) file, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (mapping == nullptr) { CloseHandle((HANDLE) file); file = nullptr; err = "CreateFileMapping failed on " + path; return false; }
    void* view = MapViewOfFile((HANDLE) mapping, FILE_MAP_READ, 0, 0, 0);
    if (view == nullptr) {
        CloseHandle((HANDLE) mapping); mapping = nullptr;
        CloseHandle((HANDLE) file); file = nullptr;
        err = "MapViewOfFile failed on " + path;
        return false;
    }
    base = (const uint8_t*) view;
    mapped_bytes = file_size;
#else
    fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) { err = "cannot open " + path; return false; }
    struct stat st{};
    if (fstat(fd, &st) != 0) { ::close(fd); fd = -1; err = "fstat failed on " + path; return false; }
    file_size = (uint64_t) st.st_size;
    if (file_size < 4096) { ::close(fd); fd = -1; err = path + " is " + std::to_string(file_size) + " B, shorter than the sfarbic header"; return false; }
    void* p = mmap(nullptr, (size_t) file_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (p == MAP_FAILED) { ::close(fd); fd = -1; err = "mmap failed on " + path; return false; }
    base = (const uint8_t*) p;
    mapped_bytes = file_size;
#endif

    // ---- the header (tools/sfarbic.py's read_header, over the mapping)
    if (std::memcmp(base, "SFARBIC\0", 8) != 0) { err = path + " is not a sfarbic file (bad magic)"; close(); return false; }
    uint32_t hdr_version = 0, hdr_flags = 0, n_sections = 0;
    std::memcpy(&hdr_version, base + 8, 4);
    std::memcpy(&hdr_flags, base + 12, 4);
    std::memcpy(&n_sections, base + 16, 4);
    if (hdr_version != kSfarbicVersion) {
        err = path + ": sfarbic v" + std::to_string(hdr_version) + ", this engine reads v" + std::to_string(kSfarbicVersion);
        close();
        return false;
    }
    if (n_sections > 64) { err = path + ": " + std::to_string(n_sections) + " sections, more than the header holds"; close(); return false; }
    uint64_t hdr_file_size = 0;
    std::memcpy(&hdr_file_size, base + kSfarbicFileSizeOff, 8);
    if (hdr_file_size != file_size) {
        err = path + ": the header says " + std::to_string(hdr_file_size) + " B, the file is " + std::to_string(file_size) + " B";
        close();
        return false;
    }
    fingerprint.assign((const char*) base + kSfarbicFingerprintOff, 64);
    for (uint32_t i = 0; i < n_sections; ++i) {
        SfarbicSection s;
        const uint8_t* e = base + 24 + 24 * (uint64_t) i;
        std::memcpy(&s.tag, e, 4);
        std::memcpy(&s.off, e + 8, 8);
        std::memcpy(&s.size, e + 16, 8);
        if (s.tag == 0) continue;   // the table is zero-padded to 4024
        if (s.off > file_size || s.size > file_size - s.off) {
            err = path + ": TAG_" + std::string(sfarbic_tag_name(s.tag)) + " [" + std::to_string(s.off) + ", +" +
                  std::to_string(s.size) + ") runs past the file's " + std::to_string(file_size) + " B";
            close();
            return false;
        }
        sections.push_back(s);
    }
    version = hdr_version;
    flags = hdr_flags;
    return true;
}


/// The --sfarbic option contract, in one place (generate.cpp's start check, and sfarbic_test): ONE file
/// supplies both families, so an explicit --pack or --native is refused, and --ple-gguf is refused too
/// (a sfarbic carries no PLE table; the engine runs --no-ple).  `err` names the first refusal.
inline bool sfarbic_check_options(bool pack_given, bool native_given, bool ple_given, std::string& err) {
    if (pack_given) {
        err = "--sfarbic supplies the pack (its index and dense sections); --pack does not apply";
        return false;
    }
    if (native_given) {
        err = "--sfarbic supplies the model (its TAG_NATIVE is the GGUF); --native does not apply";
        return false;
    }
    if (ple_given) {
        err = "--sfarbic carries no PLE table (the engine runs --no-ple); --ple-gguf does not apply";
        return false;
    }
    return true;
}

/// TAG_TABLE's two pieces (tools/sfarbic.py's to_sfarbic / to_gguf): the native_experts.txt text, and -
/// when flags bit0 says so - the hadamard.txt text that follows a u64 length.  The section is
/// [table_text][u64 had_len][hadamard_text]: the length sits right after the table text, so the split is
/// found by the hadamard text's own header (and the u64 in front of it must say so).  `table` gets the
/// table text, `hadamard` the hadamard text (empty when the flag is off).
inline bool sfarbic_table_parts(const SfarbicFile& sf, std::string& table, std::string& hadamard, std::string& err) {
    const uint8_t* p = sf.section(kSfarbicTagTable);
    const uint64_t n = sf.section_size(kSfarbicTagTable);
    if (p == nullptr) { err = "the sfarbic file has no TAG_TABLE section"; return false; }
    if ((sf.flags & kSfarbicFlagHadamard) == 0) {
        table.assign((const char*) p, (size_t) n);
        hadamard.clear();
        return true;
    }
    if (n < 8) { err = "TAG_TABLE is " + std::to_string(n) + " B, too short for the hadamard suffix"; return false; }
    // the hadamard text starts with its own version header; the u64 just before it must be its length
    static const char marker[] = "# strata hadamard";
    for (uint64_t at = 8; at + sizeof marker <= n; ++at) {
        if (std::memcmp(p + at, marker, sizeof marker - 1) != 0) continue;
        uint64_t had_len = 0;
        std::memcpy(&had_len, p + at - 8, 8);
        if (had_len != n - at) continue;
        table.assign((const char*) p, (size_t) (at - 8));
        hadamard.assign((const char*) p + at, (size_t) had_len);
        return true;
    }
    err = "TAG_TABLE has the hadamard flag but no \"# strata hadamard\" text after a matching u64 length";
    return false;
}

}  // namespace strata::artifact