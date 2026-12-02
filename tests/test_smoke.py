from importlib.metadata import version

import fxstable


def test_package_is_importable() -> None:
    assert fxstable is not None


def test_version_is_defined() -> None:
    assert version("fxstable")
