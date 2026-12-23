# Experimental single-card HIP prefill and decode

Disabled by default on Linux HIP. Use separate prefill storage
(`--no-prefill-borrow`), `--pcie-frac 0`, batch slots and a positive decode share.
The interactive chunk cap and decode lead are optional. Supported paths include

* Solo DFlash2 with ordinary batch rows and fully resident experts.
* Batch MTP with private slot KV, residual rows and draft streams.
  Prompt MTP and the slots may share immutable weights. A staged expert
  source needs stable RAM addresses for every expert missing from VRAM
  at the start of the read. The check repeats after cache changes.

For example, keep `--prefill 16384` and set `STRATA_INTERACTIVE_CHUNK=4096`
with `STRATA_DECODE_FIRST_MS=adaptive`. A long read starts with a smaller
piece, then returns to the full stride when no slot is decoding.
This changes the scheduling interval without shrinking the allocation.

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

When the batch graph needs CPU experts, the graph launcher submits it
on a worker thread. The serving thread checks host flags and the launcher's
status without querying the HIP stream until it has served the graph.
Do not enable DMA routing or helper caches on this path.

Multi-card reads, images, shared CPU pools, asynchronous cache changes
and synchronous PLE submission stay serial. Check for `serial fallback`
and count `strata hip overlap` windows to confirm that decoding advanced
during a prompt read. These are host scheduling measurements.
`STRATA_TRACE=1` also reports batch decode routes for VRAM, PCIe and CPU.
Divide VRAM routes by the sum of all three over the measured interval.
A zero denominator means the result is unavailable.
Use a GPU profiler to measure simultaneous kernel execution.

Benchmark with and without separate storage on the sequential path
to distinguish memory effects from overlap. Also check simultaneous
response validity, long-context behavior and cancellation before any
production use.
