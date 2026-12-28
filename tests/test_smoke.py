from pathlib import Path

import tilelens
from tilelens.app import main


def test_version():
    assert tilelens.__version__


def test_the_standalone_app_has_the_package_version():
    spec = (Path(__file__).parents[1] / "packaging" / "pysidedeploy.spec").read_text()
    assert f"--macos-app-version={tilelens.__version__} " in spec


def test_version_flag(capsys):
    import pytest

    with pytest.raises(SystemExit):
        main(["--version"])
    assert "tilelens" in capsys.readouterr().out
