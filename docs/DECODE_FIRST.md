# Decode first for single-GPU batch serving

Set `STRATA_DECODE_FIRST_MS` in the engine process environment before startup.
The default is 0 (disabled). Accepted values are whole milliseconds from 0
through 4000. Invalid values emit a warning and disable the feature.

When a single-GPU batch admission begins a read of at least 4096 tokens
and another slot is generating, the engine can spend this allowance on
active decode slots before starting that read. It stops when the slots
finish, cancellation is observed, or the budget expires. A window already
in progress finishes before the time check. The allowance is shared by
the active slots and is consumed at most once per admission, including
when the server resubmits a partially read prompt.

This can reduce pauses in streamed replies at the cost of delaying the
long prompt. It cannot interrupt a chunk already running. The existing
between-chunk decode share and multi-GPU scheduling are unchanged.
Look for `strata batch: decode first` in the engine log to check actual
time spent. Compare both requests' first-token and completion times under
the same arrival pattern before choosing a budget.
