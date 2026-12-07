"""Configured CLI tokens are forwarded as argv, never stringified lists."""

import pytest
from prodock.dock.single import SingleDock


@pytest.mark.parametrize(
    "value, expected",
    [
        (["--scoring", "vina"], ["--scoring", "vina"]),
        (("--custom", "path with spaces"), ["--custom", "path with spaces"]),
        ("--quiet", ["--quiet"]),
        ([], []),
    ],
)
def test_extra_args_preserve_argument_boundaries(value, expected):
    dock = SingleDock("gnina").apply_engine_options({"extra_args": value})
    assert dock._backend._extra_args == expected


@pytest.mark.parametrize("value", [None, 3, {"--scoring": "vina"}, ["--cpu", 4]])
def test_invalid_extra_args_fail_before_native_execution(value):
    with pytest.raises(ValueError, match="extra_args"):
        SingleDock("gnina").apply_engine_options({"extra_args": value})


def test_backend_option_restrictions_remain_enforced():
    with pytest.raises(ValueError, match="Unsupported"):
        SingleDock("unidock").apply_engine_options({"extra_args": ["--cpu", "4"]})


def test_regular_list_setting_is_not_expanded():
    dock = SingleDock("gnina")

    class Backend:
        def set_models(self, value):
            self.models = value

    dock._backend = Backend()
    dock.apply_engine_options({"models": ["a", "b"]})
    assert dock._backend.models == ["a", "b"]
