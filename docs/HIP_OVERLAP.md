# Experimental single-card HIP prefill and decode

Disabled by default. Build the Linux HIP geometry engine. Use separate
prefill storage (`--no-prefill-borrow`), `--pcie-frac 0`, batch slots,
a DFlash2 solo drafter without MTP fallback, and an interactive chunk
smaller than the prompt allocation. The separate storage increases VRAM
use. Verify that all experts still fit before comparing results.

Set `STRATA_HIP_OVERLAP=1` in the engine environment to keep the usual
decode-first allowance and run subsequent prompt pieces on a reader
thread while the serving thread advances the active slots. For an
earlier start, `STRATA_HIP_OVERLAP=early` ends the adaptive lead after
its probe when the projected budget exceeds two seconds. Unset the
variable to retain sequential scheduling. A third mode,
`STRATA_HIP_OVERLAP=sized`, uses the interactive chunk size in the
adaptive lead's estimate of how much work the next interleave can cover.

The main session uses its existing nonblocking prompt stream. The
verifier uses a different nonblocking stream and separate slot state.
Residency changes are suspended inside the piece. The reader joins
before checkpoint handoff, prompt preemption or another piece. Time
already spent advancing slots counts toward the regular interleave.

The opt-in excludes multi-card reads, images, host doorbells, shared
CPU pools, asynchronous cache changes, batch drafting and synchronous
PLE submission. If a guard fails, look for `serial fallback`. Check
`strata hip overlap` lines for the number of decode windows advanced
while the prompt worker ran. These are host scheduling measurements.
Use a GPU profiler to measure simultaneous kernel execution.

Benchmark with and without separate storage on the sequential path
to distinguish memory effects from overlap. Also check simultaneous
response validity, long-context behavior and cancellation before any
production use.
