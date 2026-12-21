"""Only native directory discovery enforces the Hermes release requirement."""

import os
import shutil
from importlib.metadata import distributions
from pathlib import Path
from unittest.mock import patch

import pytest
from hatchling.build import build_wheel

ROOT = Path(__file__).resolve().parents[1]
PLUGIN = "openai-codex-web"


@pytest.fixture
def native_manager(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    directory = home / "plugins" / PLUGIN
    directory.mkdir(parents=True)
    for filename in ("plugin.yaml", "__init__.py", "pyproject.toml"):
        shutil.copyfile(ROOT / filename, directory / filename)
    package = "hermes_openai_codex_web_provider"
    shutil.copytree(ROOT / package, directory / package)
    (home / "config.yaml").write_text(
        f"plugins:\n  enabled: [{PLUGIN}]\n  entries:\n"
        f"    {PLUGIN}:\n      settings:\n        model: offline\n"
    )

    # Isolate user settings and prevent unrelated bundled backends from loading.
    monkeypatch.chdir(tmp_path)
    env = {
        "HOME": str(tmp_path),
        "HERMES_HOME": str(home),
        "HERMES_BUNDLED_PLUGINS": str(tmp_path / "empty-bundle"),
    }
    with patch.dict(os.environ, env, clear=True):
        from hermes_cli.plugins import PluginManager, _clear_plugin_submodules

        manager = PluginManager()
        assert manager.home_path == home
        try:
            yield manager
        finally:
            _clear_plugin_submodules(manager)
            manager.unload(PLUGIN)


@pytest.mark.parametrize("release", ["1.0.7", "1.0.8", "1.1.0"])
def test_directory_release_gate(native_manager, release, monkeypatch):
    from agent.web_search_registry import snapshot_registration
    from hermes_cli import plugins_manifest

    monkeypatch.setattr(plugins_manifest, "running_hermes_version", lambda: release)
    native_manager.discover_and_load()

    loaded = native_manager._plugins[PLUGIN]
    assert loaded.manifest.source == "user"
    provider = snapshot_registration(PLUGIN, scope=native_manager.scope_key)
    if release == "1.0.8":
        assert loaded.enabled and not loaded.error
        directory = native_manager.home_path / "plugins" / PLUGIN
        assert Path(loaded.module.__file__) == directory / "__init__.py"
        assert isinstance(provider, loaded.module.CodexWebSearchProvider)
    else:
        assert loaded.error == f"requires hermes >=1.0.8,<1.1, running {release}"
        assert not loaded.enabled
        assert loaded.module is None
        assert provider is None


def test_wheel_has_no_hermes_plugin_entry_point(tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT)
    wheel = tmp_path / build_wheel(str(tmp_path))
    dist, = distributions(path=[str(wheel)])
    assert not dist.entry_points.select(group="hermes_agent.plugins")
