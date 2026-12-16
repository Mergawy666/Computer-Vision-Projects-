from medscreen.config import Config


def test_environment_sets_typed_values(monkeypatch):
    monkeypatch.setenv("MEDSCREEN_EPOCHS", "3")
    monkeypatch.setenv("MEDSCREEN_LEARNING_RATE", "0.01")
    monkeypatch.setenv("MEDSCREEN_DATA_DIR", "/somewhere")
    cfg = Config.from_env()
    assert (cfg.epochs, cfg.learning_rate, cfg.data_dir) == (3, 0.01, "/somewhere")


def test_explicit_values_beat_environment_and_none_is_ignored(monkeypatch):
    monkeypatch.setenv("MEDSCREEN_EPOCHS", "3")
    assert Config.from_env(epochs=7).epochs == 7
    assert Config.from_env(epochs=None).epochs == 3
