#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <stdbool.h>

typedef struct { int64_t* ptr; int64_t len; } DuckBuffer;
static DuckBuffer alloc_buf(int64_t len) {
    int64_t* p = (int64_t*)calloc((size_t)len, sizeof(int64_t));
    if (!p) { fprintf(stderr, "Out of memory\n"); exit(1); }
    return (DuckBuffer){ p, len };
}
static void free_buf(DuckBuffer* b) { if (b->ptr) { free(b->ptr); b->ptr = NULL; b->len = 0; } }

