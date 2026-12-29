"""Tests of the Blue/Green switch (crediscore.deploy.blue_green), without Docker.

A fake runner records the docker commands and answers the health probes from a
script, so every branch (switch, timeout, wrong version, rollback) is exercised.
"""

from __future__ import annotations

import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import pytest

from crediscore.deploy import blue_green as bg

ROOT = Path(__file__).resolve().parents[1]

BLUE_URL = "http://localhost:8001/health"
GREEN_URL = "http://localhost:8002/health"
NGINX_URL = "http://localhost:8080/health"


class FakeRunner:
    """Records commands, scripts health answers and a virtual clock."""

    def __init__(
        self,
        health: Mapping[str, Callable[[int], str | None]] | None = None,
        fail_on: Callable[[Sequence[str], int], int] | None = None,
    ) -> None:
        self.commands: list[tuple[list[str], dict[str, str]]] = []
        self.probes: list[str] = []
        self.time = 0.0
        self._health = dict(health or {})
        self._calls: dict[str, int] = {}
        self._fail_on = fail_on
        self.conf_at_reload: list[str] = []
        self.state_dir: Path | None = None

    def run(self, cmd: Sequence[str], env: Mapping[str, str]) -> int:
        self.commands.append((list(cmd), dict(env)))
        if "reload" in cmd and self.state_dir is not None:
            self.conf_at_reload.append(
                (self.state_dir / "active.conf").read_text(encoding="utf-8")
            )
        if self._fail_on is not None:
            return self._fail_on(cmd, len(self.commands))
        return 0

    def health(self, url: str) -> str | None:
        self.probes.append(url)
        n = self._calls.get(url, 0)
        self._calls[url] = n + 1
        answer = self._health.get(url)
        return None if answer is None else answer(n)

    def sleep(self, seconds: float) -> None:
        self.time += seconds

    def clock(self) -> float:
        return self.time


def always(value: str | None) -> Callable[[int], str | None]:
    return lambda _n: value


def after(k: int, value: str) -> Callable[[int], str | None]:
    """None for the first k probes (container starting), then ``value``."""
    return lambda n: value if n >= k else None


def make_config(tmp_path: Path, version: str = "7", **kw: float) -> bg.DeployConfig:
    return bg.DeployConfig(
        version=version,
        root=tmp_path,
        state_dir=tmp_path / "deploy" / "state",
        ports=bg.Ports(blue=8001, green=8002, nginx=8080),
        timeout_s=kw.get("timeout_s", 30.0),
        interval_s=kw.get("interval_s", 1.0),
        verify_timeout_s=kw.get("verify_timeout_s", 5.0),
    )


def runner_for(cfg: bg.DeployConfig, runner: FakeRunner) -> FakeRunner:
    runner.state_dir = cfg.state_dir
    return runner


def write_state(cfg: bg.DeployConfig, color: str) -> None:
    cfg.state_dir.mkdir(parents=True, exist_ok=True)
    (cfg.state_dir / "active_color").write_text(color + "\n", encoding="utf-8")
    (cfg.state_dir / "active.conf").write_text(
        bg.render_active_conf(color), encoding="utf-8"
    )


def commands(runner: FakeRunner) -> list[list[str]]:
    return [cmd for cmd, _env in runner.commands]


# --- pure functions -------------------------------------------------------


def test_idle_color_is_the_other_one() -> None:
    assert bg.idle_color("blue") == "green"
    assert bg.idle_color("green") == "blue"


def test_idle_color_rejects_unknown() -> None:
    with pytest.raises(ValueError):
        bg.idle_color("red")


def test_render_active_conf_is_an_upstream_block() -> None:
    conf = bg.render_active_conf("green")
    assert "upstream crediscore_active" in conf
    assert "server api-green:8000;" in conf
    assert "api-blue" not in conf
    assert "set $" not in conf
    assert conf.endswith("\n")


def test_render_active_conf_rejects_unknown() -> None:
    with pytest.raises(ValueError):
        bg.render_active_conf("red")


def test_read_active_color_defaults_to_blue(tmp_path: Path) -> None:
    assert bg.read_active_color(tmp_path / "missing") == "blue"


def test_read_active_color_reads_state(tmp_path: Path) -> None:
    (tmp_path / "active_color").write_text("green\n", encoding="utf-8")
    assert bg.read_active_color(tmp_path) == "green"


def test_read_active_color_rejects_garbage(tmp_path: Path) -> None:
    (tmp_path / "active_color").write_text("purple\n", encoding="utf-8")
    with pytest.raises(ValueError):
        bg.read_active_color(tmp_path)


def test_parse_args_requires_a_positive_integer_version() -> None:
    assert bg.parse_args(["--version", "12"]).version == "12"
    for bad in (["--version", "abc"], ["--version", "0"], ["--version", "-3"], []):
        with pytest.raises(SystemExit):
            bg.parse_args(bad)


def test_resolve_ports_precedence() -> None:
    ports = bg.resolve_ports(
        environ={"API_GREEN_PORT": "9102"},
        dotenv={"API_GREEN_PORT": "9002", "API_PORT": "9080"},
    )
    assert ports == bg.Ports(blue=8001, green=9102, nginx=9080)


def test_resolve_ports_defaults() -> None:
    assert bg.resolve_ports({}, {}) == bg.Ports(blue=8001, green=8002, nginx=8080)


# --- deploy ---------------------------------------------------------------


def test_first_deploy_goes_to_green(tmp_path: Path) -> None:
    cfg = make_config(tmp_path)
    runner = runner_for(
        cfg, FakeRunner({GREEN_URL: after(2, "7"), NGINX_URL: always("7")})
    )

    assert bg.deploy(cfg, runner) == 0

    cmds = commands(runner)
    up = cmds[0]
    assert up[:2] == ["docker", "compose"]
    assert "--profile" in up and "serving" in up
    assert up[-1] == "api-green"
    for flag in ("up", "-d", "--no-deps", "--force-recreate"):
        assert flag in up
    assert runner.commands[0][1]["CREDISCORE_MODEL_URI"] == "models:/crediscore/7"
    assert cmds[1][-4:] == ["nginx", "nginx", "-s", "reload"]
    assert "exec" in cmds[1] and "-T" in cmds[1]
    assert len(cmds) == 2
    assert runner.conf_at_reload == [bg.render_active_conf("green")]
    assert (cfg.state_dir / "active_color").read_text().strip() == "green"
    conf = (cfg.state_dir / "active.conf").read_text()
    assert conf == bg.render_active_conf("green")
    assert BLUE_URL not in runner.probes
    assert runner.probes.index(GREEN_URL) < runner.probes.index(NGINX_URL)


def test_switch_back_to_blue(tmp_path: Path) -> None:
    cfg = make_config(tmp_path, version="8")
    write_state(cfg, "green")
    runner = runner_for(
        cfg, FakeRunner({BLUE_URL: always("8"), NGINX_URL: always("8")})
    )

    assert bg.deploy(cfg, runner) == 0

    assert commands(runner)[0][-1] == "api-blue"
    assert (cfg.state_dir / "active_color").read_text().strip() == "blue"
    assert (cfg.state_dir / "active.conf").read_text() == bg.render_active_conf("blue")


def test_compose_up_failure_changes_nothing(tmp_path: Path) -> None:
    cfg = make_config(tmp_path)
    write_state(cfg, "blue")
    runner = runner_for(cfg, FakeRunner(fail_on=lambda cmd, i: 1 if i == 1 else 0))

    assert bg.deploy(cfg, runner) == 1

    assert len(runner.commands) == 1
    assert runner.probes == []
    assert (cfg.state_dir / "active.conf").read_text() == bg.render_active_conf("blue")


def test_health_timeout_does_not_switch(tmp_path: Path) -> None:
    cfg = make_config(tmp_path, timeout_s=10.0, interval_s=1.0)
    write_state(cfg, "blue")
    runner = runner_for(cfg, FakeRunner({GREEN_URL: always(None)}))

    assert bg.deploy(cfg, runner) == 1

    assert len(runner.commands) == 1  # no reload
    assert NGINX_URL not in runner.probes
    assert 8 <= runner.probes.count(GREEN_URL) <= 12
    assert runner.time >= 10.0
    assert (cfg.state_dir / "active.conf").read_text() == bg.render_active_conf("blue")
    assert (cfg.state_dir / "active_color").read_text().strip() == "blue"


def test_first_deploy_failure_writes_no_state(tmp_path: Path) -> None:
    cfg = make_config(tmp_path, timeout_s=3.0)
    runner = runner_for(cfg, FakeRunner({GREEN_URL: always(None)}))

    assert bg.deploy(cfg, runner) == 1
    assert not (cfg.state_dir / "active_color").exists()


def test_wrong_version_does_not_switch(tmp_path: Path) -> None:
    cfg = make_config(tmp_path, timeout_s=5.0)
    write_state(cfg, "blue")
    runner = runner_for(
        cfg, FakeRunner({GREEN_URL: always("6"), NGINX_URL: always("7")})
    )

    assert bg.deploy(cfg, runner) == 1

    assert len(runner.commands) == 1
    assert (cfg.state_dir / "active.conf").read_text() == bg.render_active_conf("blue")


def test_reload_failure_rolls_back(tmp_path: Path) -> None:
    cfg = make_config(tmp_path)
    write_state(cfg, "blue")

    def fail_first_reload(cmd: Sequence[str], i: int) -> int:
        return 1 if i == 2 else 0

    runner = runner_for(
        cfg,
        FakeRunner(
            {GREEN_URL: always("7"), NGINX_URL: always("7")},
            fail_on=fail_first_reload,
        ),
    )

    assert bg.deploy(cfg, runner) == 1

    cmds = commands(runner)
    assert len(cmds) == 3
    assert cmds[2][-2:] == ["-s", "reload"]
    assert runner.conf_at_reload == [
        bg.render_active_conf("green"),
        bg.render_active_conf("blue"),
    ]
    assert (cfg.state_dir / "active.conf").read_text() == bg.render_active_conf("blue")
    assert (cfg.state_dir / "active_color").read_text().strip() == "blue"


def test_verify_through_nginx_failure_rolls_back(tmp_path: Path) -> None:
    cfg = make_config(tmp_path, verify_timeout_s=4.0)
    write_state(cfg, "blue")
    runner = runner_for(
        cfg, FakeRunner({GREEN_URL: always("7"), NGINX_URL: always("6")})
    )

    assert bg.deploy(cfg, runner) == 1

    cmds = commands(runner)
    assert [c[-1] for c in cmds[1:]] == ["reload", "reload"]
    assert runner.conf_at_reload[-1] == bg.render_active_conf("blue")
    assert (cfg.state_dir / "active.conf").read_text() == bg.render_active_conf("blue")
    assert (cfg.state_dir / "active_color").read_text().strip() == "blue"
    assert runner.probes.count(NGINX_URL) >= 2


def test_rollback_on_first_deploy_restores_blue_conf(tmp_path: Path) -> None:
    cfg = make_config(tmp_path, verify_timeout_s=2.0)
    runner = runner_for(
        cfg, FakeRunner({GREEN_URL: always("7"), NGINX_URL: always(None)})
    )

    assert bg.deploy(cfg, runner) == 1
    assert (cfg.state_dir / "active.conf").read_text() == bg.render_active_conf("blue")
    assert not (cfg.state_dir / "active_color").exists()


def test_compose_commands_target_the_repo_root(tmp_path: Path) -> None:
    cfg = make_config(tmp_path)
    runner = runner_for(
        cfg, FakeRunner({GREEN_URL: always("7"), NGINX_URL: always("7")})
    )
    bg.deploy(cfg, runner)
    for cmd in commands(runner):
        assert "--project-directory" in cmd
        assert cmd[cmd.index("--project-directory") + 1] == str(tmp_path)


# --- CLI ------------------------------------------------------------------


def test_main_returns_zero_on_switch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for var in ("API_BLUE_PORT", "API_GREEN_PORT", "API_PORT"):
        monkeypatch.delenv(var, raising=False)
    runner = FakeRunner({GREEN_URL: always("3"), NGINX_URL: always("3")})
    code = bg.main(["--version", "3", "--root", str(tmp_path)], runner=runner)
    assert code == 0
    assert (tmp_path / "deploy" / "state" / "active_color").read_text().strip() == (
        "green"
    )


def test_main_returns_one_on_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for var in ("API_BLUE_PORT", "API_GREEN_PORT", "API_PORT"):
        monkeypatch.delenv(var, raising=False)
    runner = FakeRunner({GREEN_URL: always(None)})
    code = bg.main(
        ["--version", "3", "--root", str(tmp_path), "--timeout", "2"], runner=runner
    )
    assert code == 1


def test_main_reads_ports_from_dotenv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for var in ("API_BLUE_PORT", "API_GREEN_PORT", "API_PORT"):
        monkeypatch.delenv(var, raising=False)
    (tmp_path / ".env").write_text("API_GREEN_PORT=9002\nAPI_PORT=9080\n")
    runner = FakeRunner(
        {
            "http://localhost:9002/health": always("3"),
            "http://localhost:9080/health": always("3"),
        }
    )
    assert bg.main(["--version", "3", "--root", str(tmp_path)], runner=runner) == 0


def test_main_bad_state_is_exit_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state = tmp_path / "deploy" / "state"
    state.mkdir(parents=True)
    (state / "active_color").write_text("purple")
    runner = FakeRunner()
    assert bg.main(["--version", "3", "--root", str(tmp_path)], runner=runner) == 1
    assert runner.commands == []


def test_wrapper_script_runs_main() -> None:
    script = ROOT / "scripts" / "deploy_blue_green.py"
    assert script.is_file()
    result = subprocess.run(
        [sys.executable, str(script), "--help"],
        capture_output=True,
        text=True,
        cwd=ROOT,
        timeout=60,
    )
    assert result.returncode == 0
    assert "--version" in result.stdout
    bad = subprocess.run(
        [sys.executable, str(script), "--version", "abc"],
        capture_output=True,
        text=True,
        cwd=ROOT,
        timeout=60,
    )
    assert bad.returncode == 2
