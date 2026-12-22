#include <stdbool.h>

/*
 * Zero-GIL, zero-lock native C abort callback for llama.cpp (ggml_abort_callback).
 * Called on every GGML graph node during prompt prefill & token decode without
 * ever acquiring the Python GIL or any threading.Lock.
 */
bool studio_cpp_abort_cb(void *data) {
    return data != 0 && (*(volatile int *)data) != 0;
}
