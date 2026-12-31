#ifdef NDEBUG
#undef NDEBUG
#endif
#include "../src/ds4/ds4_engram_check.hpp"

#include <cassert>
#include <cstdint>
#include <cstdio>

using maya::ds4::engram_header_ok;

int main() {
    uint64_t cols = 0;
    assert(engram_header_ok(129280, 2, 4, 8, 256, 2, 517980, cols));
    assert(cols == 24);
    assert(!engram_header_ok(129280, 2, 4, 8, 256, 2, 517979, cols));
    assert(!engram_header_ok(129280, 2, 4, 8, 256, 2, 517981, cols));
    assert(!engram_header_ok(-1, 2, 4, 8, 256, 2, 517980, cols));
    assert(!engram_header_ok(0, 2, 4, 8, 256, 2, 517980, cols));
    assert(!engram_header_ok(129280, 2, 9, 8, 256, 2, 517980, cols));
    assert(!engram_header_ok(129280, 2, 1, 8, 256, 2, 517980, cols));
    assert(!engram_header_ok(129280, 2, 4, 0, 256, 2, 517980, cols));
    assert(!engram_header_ok(129280, 2, 4, 8, 0, 2, 517980, cols));
    assert(!engram_header_ok(129280, 2, 4, 8, 256, 129280, 517980, cols));
    assert(!engram_header_ok(129280, 2, 4, 8, 256, 2, 27, cols));
    std::puts("ds4_engram_check_test: OK");
    return 0;
}
