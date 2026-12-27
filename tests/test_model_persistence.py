import tomllib

from bot import commands, settings


def test_save_model_preserves_compact_toml_and_comments(tmp_path, monkeypatch):
    config = tmp_path / "settings.toml"
    config.write_text('[ai.openrouter]\nmodel="old" # keep me\n[other]\nkey=2\n')
    monkeypatch.setattr(settings, "SETTINGS_PATH", config)
    commands.save_model_to_settings('new/"model"')
    result = config.read_text()
    assert tomllib.loads(result) == {"ai": {"openrouter": {"model": 'new/"model"'}}, "other": {"key": 2}}
    assert "# keep me" in result
