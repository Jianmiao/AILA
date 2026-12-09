#include "alia_inference.h"
#include <Windows.h>
#include <iostream>

extern "C" int alia_inference_c_header_checks(void);

int main() {
    const int result = alia_inference_c_header_checks();
    if (result) {
        std::cerr << "FAIL C translation-unit ABI check " << result << '\n';
        return 1;
    }
    const auto module = GetModuleHandleW(L"AliaInference.dll");
    if (!module || !GetProcAddress(module, "alia_inference_request_read") ||
        !GetProcAddress(module, "alia_inference_client_start")) {
        std::cerr << "FAIL undecorated C exports\n";
        return 1;
    }
    std::cout << "PASS C layouts, defaults, UTF-8 errors and undecorated exports\n";
    return 0;
}
