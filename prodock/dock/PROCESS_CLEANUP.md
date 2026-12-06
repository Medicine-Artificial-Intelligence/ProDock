# External-process cancellation

`run_captured(command, log=..., timeout=..., env=...)` retains its integer return
and original timeout/KeyboardInterrupt behavior. Its default portable contract
owns the initial process group only. A child that calls `setsid()` can escape
that group. The companion `LOG.process.json` states this weaker contract; it is
never evidence of complete descendant cleanup. This mode remains available on
macOS and unsupported Linux runtimes for API compatibility.

Long Slurm benchmarks must explicitly set `PRODOCK_STRICT_PROCESS_TREE=1` and
`PRODOCK_PROCESS_TREE_QUALIFICATION=/absolute/qualification.json`. The receipt
must come from the actual controls below, with identical supervisor/client
source (including the outer wrapper), Python executable/version, kernel, machine and host. Engine `env`
overrides must include these variables. Source/runtime fingerprint caching is
limited by inode/size/mtime/ctime checks, rather than rehashing the interpreter
for every ligand. Evidence bytes are checked on every qualified invocation.

The strict guard is a separate process/session, with a caller pidfd and private
liveness pipe. It installs Linux `PR_SET_CHILD_SUBREAPER` before spawning the
engine and retains orphan descendants across double forks and new sessions.
On normal leader exit, timeout, interrupt or caller death, it discovers only
owned ancestry, stops/kills through stable pidfds, and repeatedly reaps adopted
children. Discovery uses bounded waves of at most 256 pidfds. It never sends a
numeric-PID or guessed-process-group signal in the strict path. A reused PID
cannot redirect a pidfd signal. Cleanup is complete only after no owned child
remains. This is for ordinary unprivileged engine children; changing UID/PID
namespace or disabling `/proc` access is outside the qualified contract.

Cleanup can wait beyond the engine deadline: the guard does not declare a
kernel-uninterruptible task reaped prematurely. Do not kill only the guard;
Slurm's whole-allocation cgroup is the final boundary if the kernel cannot
complete cleanup. Scheduler cgroup cancellation must be separately qualified.
On caller death the guard still publishes `LOG.process.json` atomically after
cleanup. It does not mask an incomplete/missing receipt as success.

Set `PRODOCK_QUALIFICATION_NODES` to your site’s comma-separated list of approved compute nodes. Run the following *inside an existing approved Slurm allocation*, using a
fresh attempt directory and the exact source/interpreter for later execution:

```sh
"$PYTHON" "$SOURCE/prodock/dock/process_qualification.py" \
  --tests "$SOURCE/Test/dock/test_process_guard.py" \
  --output "$ATTEMPT/qualification.json" \
  --evidence "$ATTEMPT/controls.log"
```

These CPU-only synthetic controls exercise normal stdout/stderr/exit status,
early leader exit with double-forked descendants, timeout, KeyboardInterrupt,
hard-killed callers, an unrelated process that must survive, and stale pidfds.
An eighth actual Linux control verifies that the outer guard clears cleanup
controls from the child's environment.
`PRODOCK_PROCESS_TREE_BOOTSTRAP=1` is reserved for these synthetic controls and
marks invocation receipts `synthetic_bootstrap_unqualified`; it must never be
used to bypass qualification for a molecular run. The CLI refuses non-Slurm
execution and issues no passing qualification when a control skips or fails.

Existing frozen runners and `memory_qualification.run_guarded` use independent
launch paths and are not implicitly upgraded. The actual `benchmark_guard.py`
launcher wraps one complete measured case/profile CLI, including its memory
watchdog and legacy binary launches, in one qualified supervisor:

```sh
"$PYTHON" "$SOURCE/prodock/dock/benchmark_guard.py" \
  --qualification "$QUALIFICATION" --log "$ATTEMPT/outer.log" \
  --receipt "$ATTEMPT/outer.json" --timeout 86400 \
  -- "$PYTHON" "$PUBLIC_CASE_OR_PROFILE_RUNNER" --config "$NEW_VERSIONED_CONFIG"
```

The wrapper refuses BOOTSTRAP in its incoming environment, and the supervisor
strips all three cleanup-control variables before starting the whole CLI.
Nested launches therefore retain portable behavior without per-engine guard
overhead, while remaining owned by the outer subreaper. Accept an inner memory
receipt or benchmark completion only after the outer process evidence confirms
cleanup. The enclosing common session/allocation timer includes supervisor
initialization and final receipt publication; the wrapper explicitly labels
its own elapsed time as a subtotal before final receipt publication. Do not
substitute that subtotal for complete wall time. Every launch uses fresh logs
and a fresh receipt; retries need new attempt directories and retained costs.
Adopting this launcher requires a new plan/source version, never an edit to an
existing frozen plan. Do not wrap an entire multi-case orchestration loop that
catches inner timeouts and continues: its leader remains alive, so cleanup
would occur too late to prevent contention with the next case. Guard each
measured case/profile session. `wrap_session_spec` creates an additive new
session specification with dynamic per-attempt receipt paths and an earlier
engine deadline. The updated common session owner honors `process_supervision`:
after cancellation it waits for a source-bound cleanup receipt with a fresh
session nonce before another session; otherwise it invalidates the session
and raises to abort the enclosing scheduler. It charges that observation delay
and never kills a detached guard simply because the receipt wait expired.
The helper does not mutate existing specifications. The updated session runner
is a prerequisite for new guarded specs; older runners must not consume them.

There is no hard wall-completion guarantee for kernel-blocked tasks; only
actual reaping produces a complete cleanup receipt. Slurm's allocation cgroup
remains the ultimate cancellation boundary.

Primary API references: [Linux subreaper semantics](https://man7.org/linux/man-pages/man2/PR_SET_CHILD_SUBREAPER.2const.html),
[pidfd signaling](https://man7.org/linux/man-pages/man2/pidfd_send_signal.2.html),
and [Python pidfd availability](https://docs.python.org/3/library/os.html#os.pidfd_open).

Current status: portable synthetic controls passed on macOS; actual Linux
nested-descendant qualification is pending Slurm execution. No full cleanup
claim follows from source review or skipped Linux tests.

On Linux, the strict supervisor prefers Python's `os.pidfd_open` and
`signal.pidfd_send_signal`. When CPython was built without those optional
bindings, it can use the runtime's named libc `pidfd_open` and
`pidfd_send_signal` exports through declared ctypes signatures and errno
handling. It uses zero flags and null siginfo, preserving the same stable-handle
ownership and single-process signaling. It never guesses architecture syscall
numbers or substitutes numeric-PID signaling. The selected routes are included
in `process_tree_signature().pidfd_api`; discovery is not qualification.

The Linux qualification suite executes all eight actual controls even if the
Python bindings are absent. Missing libc exports, kernel support, or permissions
fail those controls; they cannot become a skipped or successful qualification.
The source/signature change requires a new actual receipt on each execution
host/interpreter. macOS and other portable callers retain their existing
process-group-only default contract.

The native declarations follow glibc's `sys/pidfd.h`:
https://github.com/bminor/glibc/blob/glibc-2.36/sysdeps/unix/sysv/linux/sys/pidfd.h
The kernel semantics remain those of `pidfd_open(2)` and `pidfd_send_signal(2)`:
https://man7.org/linux/man-pages/man2/pidfd_open.2.html
https://man7.org/linux/man-pages/man2/pidfd_send_signal.2.html
