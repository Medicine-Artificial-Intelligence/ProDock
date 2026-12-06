# Scorer execution and cleanup

`GninaRescorer` retains its existing scoring and ranking behavior. Its subprocess runner preserves separate stdout/stderr, nonzero exit reporting and unlimited returned diagnostic text by default. Native molecular files are unchanged.

Two optional constructor arguments control diagnostics:

- `execution_log_dir`: retain a separate directory for each invocation, including stdout, stderr, process cleanup and execution receipts. Without it, temporary logs are removed after the receipt is copied into `execution_calls`.
- `execution_output_limit_bytes`: a positive integer limiting the combined returned stdout/stderr size. It is opt-in. Exceeding it raises an error after the process is reaped; the default remains unlimited.

`execution_calls` records commands, exit status, errors, elapsed time and available cleanup receipts. Successful scoring provenance includes the calls made by that scoring operation. These diagnostics may contain paths and engine messages; choose their storage location accordingly.

The portable cleanup contract owns the launched process group. On Linux, `PRODOCK_STRICT_PROCESS_TREE=1` plus a fresh `PRODOCK_PROCESS_TREE_QUALIFICATION` receipt enables the existing pidfd/subreaper supervisor, which also reaps descendants that escape into another session. A receipt must match the actual interpreter, host and guard sources; a receipt from an older package cannot certify a new package.

Default main-thread SIGTERM follows the interruption cleanup path. Explicit caller signal handlers are retained. GPU scoring uses the existing device ownership rules; a nested lease on the same device and thread is supported, while conflicting ownership is rejected.

See the [process cleanup guide](../../prodock/dock/PROCESS_CLEANUP.md) for the Linux qualification procedure.
