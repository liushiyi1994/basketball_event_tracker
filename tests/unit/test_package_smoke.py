from pathlib import Path


def test_cli_module_importable():
    from src.cli.derive_events import main

    assert callable(main)


def test_config_files_exist():
    for name in ("default.yaml", "indoor.yaml", "outdoor.yaml"):
        assert Path("configs", name).exists()
