import pytest

from chronoresolve.io.longmemeval_registry import expand_variants, resolve_download_path


@pytest.mark.unit
def test_expand_variants_all() -> None:
    assert expand_variants("all") == ["oracle", "s", "m"]


@pytest.mark.unit
def test_resolve_download_path_uses_expected_filename() -> None:
    path = resolve_download_path("data/longmemeval", "oracle")
    assert str(path).endswith("longmemeval_oracle.json")