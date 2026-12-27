#pragma once
/* Leopard has no posix_memalign. Its malloc is 16-byte aligned and valloc is page aligned; both work with free(). */
#include <stdlib.h>
#include <errno.h>
static inline int forge_leopard_memalign(void** p, size_t a, size_t n) {
    if (a > 4096) return EINVAL;
    void* q = a <= 16 ? malloc(n) : valloc(n);
    if (!q) return ENOMEM;
    *p = q; return 0;
}
#define posix_memalign forge_leopard_memalign
#include <string.h>
static inline size_t forge_leopard_strnlen(const char* s, size_t n) {
    const void* e = memchr(s, 0, n);
    return e ? (size_t)((const char*)e - s) : n;
}
#define strnlen forge_leopard_strnlen
