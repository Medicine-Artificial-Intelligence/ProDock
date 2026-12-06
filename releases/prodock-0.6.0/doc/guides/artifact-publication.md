# Prepared artifact publication

ProDock preparation returns only after it has verified the complete output set. Existing destinations—including empty directories and dangling symbolic links—are never replaced.

The default `auto` policy first attempts an exclusive atomic directory rename. Filesystems that support this operation expose the complete directory at once. If a valid, same-filesystem request reports that the operation is unsupported, ProDock reserves a new real directory, publishes complete files without replacing existing paths, and writes a hash-bound completion marker last. In that mode the directory is visible while work is pending; its existence alone does not mean preparation succeeded.

The returned `publication` metadata identifies the actual mode:

| Mode | Visibility |
| --- | --- |
| `atomic_directory` | The complete directory appears atomically. |
| `committed_directory` | Complete files appear individually; the verified completion marker makes the set usable. |

Both modes preserve real directory paths and reject collisions. Neither asserts crash durability. The default changes filesystem publication only, without changing molecular preparation settings.

Use the strict policy when complete-directory atomic visibility is required:

```python
prep.set_publication_policy("strict")
```

The public `ProDockPipeline` constructor and `prodock()` function expose the same choice as `ligand_publication_policy="strict"`. Their default is `"auto"`. The executed policy, returned publication records and preparation failure diagnoses are retained once in run provenance; individual poses link to that preparation record.

The direct audited ligand, cached ligand, cached preserved receptor, Meeko receptor and P2Rank APIs also accept `publication_policy="strict"`. Unsupported filesystems then raise an error instead of using committed-directory visibility. `prodock.reuse.publish_directory` remains the strict low-level primitive.

Retain the returned completion digest when saving or reusing a result:

```python
from pathlib import Path
from prodock.reuse import verify_publication

completion = result["publication"]["manifest"]
verify_publication(
    Path(completion["path"]).parent,
    expected_manifest_sha256=completion["sha256"],
)
```

Verification rejects missing or changed files, extra files, symbolic links, and a changed completion record. Public ligand engine selection performs this check and also verifies the separately published ligand file. That file is an independent copy: editing it does not alter retained preparation artifacts.

An interrupted committed publication retains an uncompleted directory with a pending marker. ProDock does not adopt, overwrite or automatically delete it on retry. Keep it for diagnosis and choose a fresh output destination. Legacy artifact directories without publication markers remain readable through compatibility APIs, but do not gain the new completion guarantee.
