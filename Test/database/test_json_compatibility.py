"""Exact storage encoding, mutation ordering and reentrant encoder contracts."""

from collections import UserDict
from concurrent.futures import ThreadPoolExecutor
import json
import os
import random

import numpy as np
import pandas as pd
import pytest

from prodock.database.serialization import json_dumps, json_dumps_list
from prodock.database.investigation import _dump


def legacy_dict(value):
    if value is None:
        return "{}"
    try:
        if pd.isna(value):
            return "{}"
    except Exception:
        pass
    return json.dumps(dict(value), ensure_ascii=False, default=str)


@pytest.mark.parametrize(
    "value",
    [
        None,
        {},
        {"text": "α你好", "float": -0.0},
        {"indices": [1, 2], "nan": float("nan"), "nested": {"b": True}},
        UserDict({"value": 4}),
        [("a", 2)],
        float("nan"),
        pd.NA,
        np.float64("nan"),
    ],
)
def test_exact_metadata_encoding(value):
    assert json_dumps(value) == legacy_dict(value)


@pytest.mark.parametrize("value", [None, [], (), [1, 3], (1, "α", -0.0), [float("nan"), None, {"a": 2}]])
def test_exact_indices_encoding(value):
    assert json_dumps_list(value) == json.dumps(list(value or []), ensure_ascii=False, default=str)


def test_snapshots_survive_reentrant_mutation():
    mapping, sequence = {}, []

    class Callback:
        def __str__(self):
            mapping["later"] = 99
            sequence.append(99)
            return json_dumps({"nested": [1, 2]})

    mapping["callback"] = Callback()
    sequence.append(Callback())
    assert json.loads(json_dumps(mapping)) == {"callback": '{"nested": [1, 2]}'}
    sequence[:] = [Callback()]
    assert json.loads(json_dumps_list(sequence)) == ['{"nested": [1, 2]}']


def test_parallel_calls_keep_independent_state():
    def encode(i):
        value = {"id": i, "text": "α", "list": [i]}
        return json_dumps(value), _dump(value)

    with ThreadPoolExecutor(max_workers=4) as pool:
        for i, (stored, exported) in enumerate(pool.map(encode, range(100))):
            expected = {"id": i, "text": "α", "list": [i]}
            assert stored == legacy_dict(expected)
            assert exported == json.dumps(expected, sort_keys=True, allow_nan=False, separators=(",", ":"))


def test_cycles_and_export_nonfinite_still_rejected():
    cyclic = {}
    cyclic["self"] = cyclic
    with pytest.raises(ValueError, match="Circular reference"):
        json_dumps(cyclic)
    with pytest.raises(ValueError):
        _dump({"value": float("nan")})


def test_plain_arrays_do_not_hide_custom_values_cycles_or_depth():
    from prodock.database._bulk_interactions import _plain, _PLAIN_MAX_DEPTH

    class ObservableList(list):
        def __iter__(self):
            raise AssertionError("Compatibility scan must not call user code")

    class CustomInt(int):
        pass

    assert _plain({"a": [1, 2, 3], "b": (1.0, None)})
    assert not _plain({"a": [CustomInt(1)]})
    assert not _plain({"a": ObservableList([1])})
    cyclic = []
    cyclic.append(cyclic)
    assert not _plain({"a": cyclic})
    shared = [1, 2]
    assert _plain({"a": shared, "b": [shared, shared]})
    deep = [1]
    for _ in range(_PLAIN_MAX_DEPTH):
        deep = [deep]
    assert not _plain(deep)


def test_native_scan_matches_python_and_retains_fallback(monkeypatch):
    from prodock.database import _bulk_interactions as bulk

    native = bulk._native_plain
    if os.environ.get("PRODOCK_REQUIRE_NATIVE") == "1":
        assert native is not None, "Installed wheel must contain the native accelerator"
    rng = random.Random(519)

    class CustomInt(int):
        pass

    class ObservableDict(dict):
        def items(self):
            raise AssertionError("Do not invoke custom mappings")

    atoms = [None, True, 1, 2.5, "α", b"bytes", CustomInt(1), ObservableDict()]
    pool = list(atoms)
    for _ in range(1000):
        children = [rng.choice(pool) for _ in range(rng.randrange(5))]
        value = dict(enumerate(children)) if rng.randrange(2) else children
        pool.append(value)
    cycle = []
    cycle.append(cycle)
    pool.append(cycle)
    left, right = {}, []
    left["right"] = right
    right.append(left)
    pool.extend([left, right, [{"value": []} for _ in range(5000)]])
    shared = {"atoms": list(range(20)), "coordinates": (1.0, -2.0, 3.0)}
    pool.append([shared] * 5000)
    for depth in [127, 128, 129, 150]:
        value = [1]
        for _ in range(depth):
            value = [value]
        pool.append(value)
    for value in pool:
        expected = bulk._plain_python(value)
        if native is not None:
            assert native(value) == expected
        assert bulk._plain(value) == expected
    monkeypatch.setattr(bulk, "_native_plain", None)
    for value in pool:
        assert bulk._plain(value) == bulk._plain_python(value)


def test_native_indices_preserve_bytes_and_decline_custom_conversions():
    from prodock.database import _bulk_interactions as bulk

    native = bulk._native_indices
    if os.environ.get("PRODOCK_REQUIRE_NATIVE") == "1":
        assert native is not None
    cases = [
        [],
        (),
        [0, 1, -1],
        (-(2**63), 2**63 - 1),
        [2**80],
        [True],
        [1.0],
        ["α"],
        [None],
        [[1, 2]],
        [1] * 5000,
    ]
    for value in cases:
        expected = json.dumps(value, ensure_ascii=False, default=str)
        assert bulk._indices(value) == expected
        if native is not None:
            encoded = native(value)
            assert encoded is None or encoded == expected

    class ObservableInt(int):
        def __str__(self):
            raise AssertionError("Native encoder must not call user conversions")

    if native is not None:
        assert native([ObservableInt(2)]) is None
