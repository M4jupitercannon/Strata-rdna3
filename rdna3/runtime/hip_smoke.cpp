// Smoke probe: do the expected gfx1100 devices really allocate, compute and return data?  No model, no engine.
//
//   hip_smoke [--devices N] [--mib M] [--timeout S]      defaults 8, 64, 120
//
// First every visible device is checked (count, architecture, distinct PCI address); nothing runs on a device before
// that passes.  Then, one device at a time: allocate two buffers of M MiB, upload, run a kernel, read back and compare
// every word with the CPU's answer.  One JSON line per device on stdout, then one summary line; errors on stderr.
// Exit: 0 all passed, 1 failed, 2 usage, 124 the time limit was reached.
#include <hip/hip_runtime.h>

#include <cerrno>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <set>
#include <string>
#include <unistd.h>
#include <vector>

static const char * const ARCH = "gfx1100";
static const unsigned BLOCK = 256;

// depends on the input, the position and the device, so neither old memory nor another card's result can pass
__host__ __device__ static inline uint32_t mix(uint32_t x, uint32_t i, uint32_t seed) {
    x = (x ^ seed) * 2654435761u;
    return ((x << 13) | (x >> 19)) + i;
}

__global__ void smoke_kernel(const uint32_t * in, uint32_t * out, uint32_t n, uint32_t seed) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = mix(in[i], i, seed);
}

static volatile sig_atomic_t testing = -1;   // the device under test; -1 while the devices are listed

static void on_alarm(int) {   // only async-signal-safe calls: no printf, and stdout is flushed after every device instead
    char m[] = "hip_smoke: FAILED: device ??: time limit reached\n";
    static const char listing[] = "hip_smoke: FAILED: time limit reached while listing the devices\n";
    const int d = testing;
    if (d < 0) {
        (void) !write(2, listing, sizeof listing - 1);
    } else {
        char * p = std::strchr(m, '?');   // at most 64 devices
        if (d > 9) *p++ = char('0' + d / 10);
        *p++ = char('0' + d % 10);
        const char * rest = std::strchr(m, 0) - std::strlen(": time limit reached\n");
        (void) !write(2, m, size_t(p - m));
        (void) !write(2, rest, std::strlen(rest));
    }
    _exit(124);
}

static int fail(const std::string & m) {
    std::fflush(stdout);
    std::fprintf(stderr, "hip_smoke: FAILED: %s\n", m.c_str());
    return 1;
}

static bool number(const char * s, long max, long & v) {
    char * end = nullptr;
    errno = 0;
    v = std::strtol(s, &end, 10);
    return *s >= '1' && *s <= '9' && !*end && !errno && v <= max;
}

struct Buffers {
    uint32_t * in = nullptr;
    uint32_t * out = nullptr;
    ~Buffers() {   // the error paths; the good path frees and checks
        if (in) (void) hipFree(in);
        if (out) (void) hipFree(out);
    }
};

static std::string run_device(int d, size_t bytes) {
#define TRY(call)                                                                                                      \
    do {                                                                                                               \
        const hipError_t e = (call);                                                                                   \
        if (e != hipSuccess) return std::string(#call) + ": " + hipGetErrorName(e);                                    \
    } while (0)
    const uint32_t n = uint32_t(bytes / 4), seed = 0x9e3779b9u * uint32_t(d + 1);
    std::vector<uint32_t> host(n), back(n);
    for (uint32_t i = 0; i < n; ++i) host[i] = i * 7u + 3u;

    TRY(hipSetDevice(d));
    Buffers b;
    TRY(hipMalloc(&b.in, bytes));
    TRY(hipMalloc(&b.out, bytes));
    TRY(hipMemset(b.out, 0, bytes));
    TRY(hipMemcpy(b.in, host.data(), bytes, hipMemcpyHostToDevice));
    (void) hipGetLastError();   // it keeps the last failure, maybe another device's, until it is read: forget that one
    smoke_kernel<<<(n + BLOCK - 1) / BLOCK, BLOCK>>>(b.in, b.out, n, seed);
    TRY(hipGetLastError());
    TRY(hipDeviceSynchronize());
    TRY(hipMemcpy(back.data(), b.out, bytes, hipMemcpyDeviceToHost));
    for (uint32_t i = 0; i < n; ++i) {
        const uint32_t want = mix(host[i], i, seed);
        if (back[i] != want) {
            char m[120];
            std::snprintf(m, sizeof m, "wrong result at word %u: got %08x, expected %08x", i, back[i], want);
            return m;
        }
    }
    uint32_t * p = b.in;
    b.in = nullptr;
    TRY(hipFree(p));
    p = b.out;
    b.out = nullptr;
    TRY(hipFree(p));
    return "";
#undef TRY
}

int main(int argc, char ** argv) {
    long want = 8, mib = 64, limit = 120;
    for (int i = 1; i < argc; i += 2) {
        const std::string a = argv[i];
        const char * v = i + 1 < argc ? argv[i + 1] : "";
        if (!(a == "--devices" && number(v, 64, want)) && !(a == "--mib" && number(v, 1024, mib)) &&
            !(a == "--timeout" && number(v, 3600, limit))) {
            std::fprintf(stderr, "usage: hip_smoke [--devices 1..64] [--mib 1..1024] [--timeout 1..3600]\n");
            return 2;
        }
    }
    std::signal(SIGALRM, on_alarm);
    alarm(unsigned(limit));

    int count = 0;
    const hipError_t e = hipGetDeviceCount(&count);
    if (e == hipErrorNoDevice || (e == hipSuccess && count == 0))
        return fail("no HIP device is visible (is /dev/kfd there and readable? HIP_VISIBLE_DEVICES, ROCR_VISIBLE_DEVICES?)");
    if (e != hipSuccess) return fail(std::string("hipGetDeviceCount: ") + hipGetErrorName(e));
    if (count != want) return fail(std::to_string(count) + " devices are visible, expected " + std::to_string(want));

    std::vector<hipDeviceProp_t> props(count);
    std::vector<std::string> pci(count);
    std::set<std::string> seen;
    for (int d = 0; d < count; ++d) {
        const std::string who = "device " + std::to_string(d) + ": ";
        if (const hipError_t r = hipGetDeviceProperties(&props[d], d); r != hipSuccess)
            return fail(who + "hipGetDeviceProperties: " + hipGetErrorName(r));
        const std::string arch(props[d].gcnArchName, strnlen(props[d].gcnArchName, sizeof props[d].gcnArchName));
        if (arch.substr(0, arch.find(':')) != ARCH) return fail(who + "architecture is '" + arch + "', expected " + ARCH);
        char id[64] = "";
        if (const hipError_t r = hipDeviceGetPCIBusId(id, sizeof id, d); r != hipSuccess)
            return fail(who + "hipDeviceGetPCIBusId: " + hipGetErrorName(r));
        pci[d] = id;
        if (!seen.insert(pci[d]).second) return fail(who + "PCI address " + pci[d] + " is already another device's");
    }

    int bad = 0;
    for (int d = 0; d < count; ++d) {   // a bad card does not hide the state of the others
        testing = d;
        const std::string err = run_device(d, size_t(mib) << 20);
        std::printf("{\"device\": %d, \"arch\": \"%s\", \"pci\": \"%s\", \"memory_mib\": %zu, \"tested_mib\": %ld, \"ok\": %s}\n",
                    d, ARCH, pci[d].c_str(), props[d].totalGlobalMem >> 20, 2 * mib, err.empty() ? "true" : "false");
        std::fflush(stdout);   // a later card that hangs must not take this result with it
        if (!err.empty()) {
            fail("device " + std::to_string(d) + ": " + err);
            ++bad;
        }
    }
    std::printf("{\"devices\": %d, \"passed\": %d, \"ok\": %s}\n", count, count - bad, bad ? "false" : "true");
    return bad ? 1 : 0;
}
