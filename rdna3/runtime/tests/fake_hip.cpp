// A stand-in for libamdhip64 for the tests of hip_smoke: LD_PRELOAD it and the real probe binary sees invented devices.
//   FAKE_ARCHS  comma list, one architecture per device (empty: no device)
//   FAKE_FAULT  none | malloc | memset | upload | launch | sync | download | free | kernel_noop | readback | same_pci | hang | hang_list
//               (all but same_pci hit device FAKE_BAD only)
// Like the real runtime, it keeps a failure until hipGetLastError reads it; later successes do not clear it.
// It computes the probe's kernel on the CPU.  A pass here proves the probe's logic and nothing about a GPU.
#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <string>
#include <unistd.h>
#include <vector>

static int current = 0;
static dim3 grid, block;
static hipError_t last = hipSuccess;

static hipError_t done(hipError_t e) {
    if (e != hipSuccess) last = e;
    return e;
}

static std::vector<std::string> archs() {
    std::vector<std::string> v;
    const char * e = getenv("FAKE_ARCHS");
    std::stringstream s(e ? e : "");
    for (std::string a; std::getline(s, a, ',');) v.push_back(a);
    return v;
}
static bool fault(const char * name) {
    const char * f = getenv("FAKE_FAULT");
    const char * b = getenv("FAKE_BAD");
    return f && !strcmp(f, name) && current == (b ? atoi(b) : 0);
}

extern "C" {
hipError_t hipGetDeviceCount(int * n) {
    if (fault("hang_list")) for (;;) pause();
    *n = int(archs().size());
    return done(*n ? hipSuccess : hipErrorNoDevice);
}
hipError_t hipGetDevicePropertiesR0600(hipDeviceProp_tR0600 * p, int d) {
    memset(p, 0, sizeof *p);
    snprintf(p->gcnArchName, sizeof p->gcnArchName, "%s", archs().at(d).c_str());
    p->totalGlobalMem = size_t(48) << 30;
    return hipSuccess;
}
hipError_t hipDeviceGetPCIBusId(char * s, int len, int d) {
    const char * f = getenv("FAKE_FAULT");
    snprintf(s, len, "0000:%02x:00.0", f && !strcmp(f, "same_pci") ? 1 : d + 1);
    return hipSuccess;
}
hipError_t hipSetDevice(int d) { current = d; return hipSuccess; }
hipError_t hipMalloc(void ** p, size_t n) {
    if (fault("malloc")) return done(hipErrorOutOfMemory);
    *p = malloc(n);
    return hipSuccess;
}
hipError_t hipFree(void * p) {
    if (fault("free")) return done(hipErrorInvalidValue);
    free(p);
    return hipSuccess;
}
hipError_t hipMemset(void * p, int v, size_t n) {
    if (fault("memset")) return done(hipErrorInvalidValue);
    memset(p, v, n);
    return hipSuccess;
}
hipError_t hipMemcpy(void * to, const void * from, size_t n, hipMemcpyKind kind) {
    if (fault(kind == hipMemcpyDeviceToHost ? "download" : "upload")) return done(hipErrorInvalidValue);
    memcpy(to, from, n);
    if (kind == hipMemcpyDeviceToHost && fault("readback")) static_cast<char *>(to)[n - 1] ^= 1;   // one bit, last word
    return hipSuccess;
}
hipError_t hipGetLastError() {
    const hipError_t e = last;
    last = hipSuccess;
    return e;
}
hipError_t hipDeviceSynchronize() {
    if (fault("hang")) for (;;) pause();
    if (fault("sync")) return done(hipErrorInvalidValue);
    return hipSuccess;
}
const char * hipGetErrorName(hipError_t e) {
    return e == hipErrorOutOfMemory ? "hipErrorOutOfMemory" : e == hipErrorLaunchFailure ? "hipErrorLaunchFailure" : e == hipErrorInvalidValue ? "hipErrorInvalidValue" : "other";
}

void ** __hipRegisterFatBinary(const void *) { static void * h; return &h; }
void __hipUnregisterFatBinary(void **) {}
void __hipRegisterFunction(void **, const void *, char *, const char *, unsigned, void *, void *, void *, void *, int *) {}
hipError_t __hipPushCallConfiguration(dim3 g, dim3 b, size_t, hipStream_t) { grid = g; block = b; return hipSuccess; }
hipError_t __hipPopCallConfiguration(dim3 * g, dim3 * b, size_t * m, hipStream_t * s) {
    *g = grid; *b = block; *m = 0; *s = nullptr;
    return hipSuccess;
}
hipError_t hipLaunchKernel(const void *, dim3, dim3, void ** a, size_t, hipStream_t) {
    if (fault("launch")) return done(hipErrorLaunchFailure);
    if (fault("kernel_noop")) return hipSuccess;
    const uint32_t * in = *static_cast<uint32_t **>(a[0]);
    uint32_t * out = *static_cast<uint32_t **>(a[1]);
    const uint32_t n = *static_cast<uint32_t *>(a[2]), seed = *static_cast<uint32_t *>(a[3]);
    for (uint32_t i = 0; i < n && i < grid.x * block.x; ++i) {
        const uint32_t x = (in[i] ^ seed) * 2654435761u;
        out[i] = ((x << 13) | (x >> 19)) + i;
    }
    return hipSuccess;
}
}
