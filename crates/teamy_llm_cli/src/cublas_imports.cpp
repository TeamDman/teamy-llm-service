#include <windows.h>
#include <delayimp.h>

// Convert only MSVC delay-load failures. Retain the underlying Windows
// loader error (e.g. ERROR_BAD_EXE_FORMAT), not just the exception class.
static int delay_error(EXCEPTION_POINTERS *exception, HRESULT *failure) {
    const auto *record = exception->ExceptionRecord;
    if (record->ExceptionCode != VcppException(ERROR_SEVERITY_ERROR, ERROR_MOD_NOT_FOUND) &&
        record->ExceptionCode != VcppException(ERROR_SEVERITY_ERROR, ERROR_PROC_NOT_FOUND)) {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    auto code = HRESULT_CODE(record->ExceptionCode);
    if (record->NumberParameters == 1 && record->ExceptionInformation[0]) {
        const auto *info = reinterpret_cast<const DelayLoadInfo *>(record->ExceptionInformation[0]);
        if (info->dwLastError != ERROR_SUCCESS) {
            code = info->dwLastError;
        }
    }
    *failure = HRESULT_FROM_WIN32(code);
    return EXCEPTION_EXECUTE_HANDLER;
}

extern "C" HRESULT teamy_resolve_cublas(const char *name) {
    HRESULT failure = E_FAIL;
    __try {
        const auto status = __HrLoadAllImportsForDll(name);
        // Tests and library consumers normally import eagerly. In that
        // case the image has no delay descriptor, but the import is live.
        if (status == HRESULT_FROM_WIN32(ERROR_MOD_NOT_FOUND) && GetModuleHandleA(name)) {
            return S_OK;
        }
        return status;
    } __except (delay_error(GetExceptionInformation(), &failure)) {
        return failure;
    }
}
