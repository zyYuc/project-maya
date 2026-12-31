#ifdef NDEBUG
#undef NDEBUG
#endif
#include "../src/ds4/ds4_slot_check.hpp"

#include <cassert>
#include <climits>
#include <cstdint>
#include <cstdio>

using maya::ds4::slot_mark_ok;
using maya::ds4::slot_token_ok;

int main() {
    assert(slot_token_ok(0, 10));
    assert(slot_token_ok(9, 10));
    assert(!slot_token_ok(10, 10));
    assert(!slot_token_ok(-1, 10));
    assert(!slot_token_ok(INT32_MIN, 10));
    assert(!slot_token_ok(INT32_MAX, 10));
    assert(!slot_token_ok(0, 0));

    assert(slot_mark_ok(0, 1, 1));
    assert(slot_mark_ok(0, 5, 5));
    assert(slot_mark_ok(2, 3, 5));
    assert(!slot_mark_ok(-1, 1, 5));
    assert(!slot_mark_ok(0, 0, 5));
    assert(!slot_mark_ok(0, 6, 5));
    assert(!slot_mark_ok(5, 1, 5));
    assert(!slot_mark_ok(6, 1, 5));
    assert(!slot_mark_ok(1, UINT64_MAX, 10));
    assert(!slot_mark_ok(10, UINT64_MAX - 9, 5));
    assert(!slot_mark_ok(0, UINT64_MAX, 1));
    assert(!slot_mark_ok(INT64_MAX, 2, 10));
    std::puts("ds4_slot_check_test: OK");
    return 0;
}
