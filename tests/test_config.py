import importlib

from nsa_cassation import config


def test_data_dir_defaults_to_repo_data(monkeypatch):
    monkeypatch.delenv("DATA_DIR", raising=False)
    try:
        reloaded = importlib.reload(config)
        assert reloaded.DATA_DIR == (reloaded.REPO_ROOT / "data").resolve()
        assert (reloaded.REPO_ROOT / "pyproject.toml").is_file()
    finally:
        monkeypatch.undo()
        importlib.reload(config)


def test_data_dir_follows_environment(monkeypatch, tmp_path):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    try:
        reloaded = importlib.reload(config)
        assert reloaded.DATA_DIR == tmp_path.resolve()
        assert reloaded.NSA_RAW_DIR == tmp_path.resolve() / "raw" / "pl-nsa"
    finally:
        monkeypatch.undo()
        importlib.reload(config)
