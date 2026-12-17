#include "../assistant/asst_internal.h"
#ifdef _WIN32

const char *asst_sbx_kind(void) { return "win32-job"; }

bool asst_sbx_lock(const asst_sbx_spec *sp, char *err, size_t errn) {
    (void)sp;
    if (err && errn) err[0] = '\0';
    return true;
}

#endif
