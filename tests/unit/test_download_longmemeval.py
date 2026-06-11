from pathlib import Path

import pytest

from chronoresolve.download_longmemeval import download_variant


@pytest.mark.unit
def test_download_variant_dry_run(tmp_path: Path) -> None:
    result = download_variant("oracle", tmp_path, dry_run=True)
    assert result["variant"] == "oracle"
    assert result["status"] == "planned"
    assert result["exists"] is False