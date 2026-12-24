from copy import deepcopy

import pytest

from src.config import load_config, project_path, validate


def test_project_paths_with_spaces(tmp_path, monkeypatch):
    root = tmp_path / "project path"
    root.mkdir()
    monkeypatch.chdir(tmp_path)
    assert project_path("artifacts/example", root) == root / "artifacts" / "example"
    assert project_path(tmp_path, root) == tmp_path


def test_default_config_and_explicit_oom_fallback(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    baseline = load_config()
    fallback = load_config(sequence_length=1024)
    assert baseline["training"]["sequence_length"] == 2048
    assert fallback["training"]["sequence_length"] == 1024
    fallback["training"]["sequence_length"] = 2048
    assert baseline == fallback


@pytest.mark.parametrize(
    ("section", "key", "value"),
    [
        ("data", "model", "example/other-model"),
        ("data", "dataset_revision", "main"),
        ("training", "accumulation", 8),
        ("training", "dtype", "bfloat16"),
        ("training", "sequence_length", 512),
        ("training", "packing", True),
        ("serving", "tensor_parallel_size", 2),
        ("serving", "backend_image_digest", "latest"),
    ],
)
def test_invalid_config_values(section, key, value):
    config = deepcopy(load_config())
    config[section][key] = value
    with pytest.raises(ValueError):
        validate(config)


def test_malformed_config(tmp_path):
    path = tmp_path / "invalid.yaml"
    path.write_text("- foo", encoding="utf-8")
    with pytest.raises(ValueError, match="mapping"):
        load_config(path)
