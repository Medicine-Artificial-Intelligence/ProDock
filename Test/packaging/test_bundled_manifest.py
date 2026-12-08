"""Verify the external-engine distribution and retain historical notice evidence."""
import hashlib
import json
from pathlib import Path

import prodock


def test_installed_distribution_excludes_inherited_engines_and_preserves_notices():
    root = Path(prodock.__file__).resolve().parent / 'dock/binary'
    distribution = json.loads((root / 'distribution.json').read_text())
    assert distribution['schema'] == 'prodock.external-engine-distribution.v1'
    assert distribution['bundled_executables'] == ['gnina']
    excluded = {'qvina', 'qvina-w', 'smina'}
    assert set(distribution['excluded_inherited_executables']) == excluded
    for name in excluded:
        assert not (root / name).exists(), 'Inherited engine must not be shipped: ' + name
    historical = distribution['historical_manifest']
    manifest_path = root / historical['path']
    assert hashlib.sha256(manifest_path.read_bytes()).hexdigest() == historical['sha256']
    manifest = json.loads(manifest_path.read_text())
    assert manifest['schema'] == 'prodock-bundled-executable-provenance-v1'
    assert manifest['release_provenance_complete'] is False
    assert {row['path'] for row in manifest['executables']} == excluded
    # Notices remain authenticated historical evidence; removing the binaries
    # does not rewrite the earlier provenance audit as a successful build audit.
    for row in [*manifest['license_files'], manifest['notices']]:
        path = (root / row['path']).resolve()
        assert path.is_relative_to(root)
        data = path.read_bytes()
        assert len(data) == row['size_bytes']
        assert hashlib.sha256(data).hexdigest() == row['sha256']
        assert hashlib.sha1(b'blob ' + str(len(data)).encode() + b'\0' + data).hexdigest() == row['git_blob_sha1']
    licenses = {row['path'] for row in manifest['license_files']}
    assert all(set(row['license_paths']) <= licenses for row in manifest['executables'])
