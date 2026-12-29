"""Blue/Green switch of the CrediScore API behind Nginx (lot E2).

Two API containers run side by side (``api-blue``, ``api-green``, same image).
Nginx sends the traffic to the *active* color through an ``upstream`` block
written in ``deploy/state/active.conf`` (git-ignored, generated at the first
run, blue by default). Deploying version ``<n>``:

1. recreate the *idle* color with ``CREDISCORE_MODEL_URI=models:/crediscore/<n>``
   (``docker compose --profile serving up -d --no-deps --force-recreate``);
2. probe ``http://localhost:<idle port>/health`` until ``model_version == <n>``
   (timeout: failure, nothing switched);
3. write the idle color into ``active.conf`` and ``nginx -s reload``;
4. check through Nginx (``http://localhost:<API_PORT>/health``) that the
   answer is ``<n>``; otherwise restore the previous ``active.conf``, reload,
   failure;
5. record the new color in ``deploy/state/active_color``.

Exit code: 0 = traffic switched to ``<n>``; 1 = failure, nothing switched or
rolled back; 2 = bad arguments. The Prefect training flow calls it after a
promotion (docs/handoff/deploiement-apres-promotion.md).

Ports (shell environment first, then the repo's ``.env``, then defaults):
``API_BLUE_PORT`` (8001), ``API_GREEN_PORT`` (8002), ``API_PORT`` (8080).

Usage:
    docker compose --profile serving up -d        # once: MinIO, MLflow, API, Nginx
    python scripts/deploy_blue_green.py --version 3
    python -m crediscore.deploy.blue_green --version 3 --timeout 300
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from dotenv import dotenv_values

COLORS = ("blue", "green")
DEFAULT_ACTIVE = "blue"
API_CONTAINER_PORT = 8000
MODEL_NAME = "crediscore"
DEFAULT_PORTS = {"API_BLUE_PORT": 8001, "API_GREEN_PORT": 8002, "API_PORT": 8080}
STATE_DIR = Path("deploy") / "state"
COLOR_FILE = "active_color"
CONF_FILE = "active.conf"


@dataclass(frozen=True)
class Ports:
    """Host ports: each color (direct health probe) and Nginx."""

    blue: int
    green: int
    nginx: int

    def of(self, color: str) -> int:
        """Host port of ``color``."""
        _check_color(color)
        return self.blue if color == "blue" else self.green


@dataclass(frozen=True)
class DeployConfig:
    """Everything one deployment needs, resolved by ``main``."""

    version: str
    root: Path
    state_dir: Path
    ports: Ports
    timeout_s: float = 180.0
    interval_s: float = 2.0
    verify_timeout_s: float = 20.0


class Runner(Protocol):
    """Side effects of a deployment, injected so tests need no Docker."""

    def run(self, cmd: Sequence[str], env: Mapping[str, str]) -> int:
        """Run ``cmd`` with ``env`` added to the environment; return its code."""
        ...

    def health(self, url: str) -> str | None:
        """``model_version`` from a 200 ``/health`` answer, else ``None``."""
        ...

    def sleep(self, seconds: float) -> None:
        """Wait ``seconds``."""
        ...

    def clock(self) -> float:
        """Monotonic time in seconds."""
        ...


class SystemRunner:
    """Real runner: subprocess, urllib, time."""

    def __init__(self, cwd: Path) -> None:
        self.cwd = cwd

    def run(self, cmd: Sequence[str], env: Mapping[str, str]) -> int:
        """Run ``cmd`` in the repo root with ``env`` on top of ``os.environ``."""
        try:
            done = subprocess.run(
                list(cmd), cwd=self.cwd, env={**os.environ, **env}, check=False
            )
        except OSError as exc:  # docker not installed / not on PATH
            _log(f"cannot run {cmd[0]}: {exc}")
            return 127
        return done.returncode

    def health(self, url: str) -> str | None:
        """GET ``url``; the ``model_version`` field of a 200 JSON answer."""
        try:
            with urllib.request.urlopen(url, timeout=5) as resp:  # noqa: S310
                if resp.status != 200:
                    return None
                body = json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, OSError, ValueError):
            return None
        version = body.get("model_version") if isinstance(body, dict) else None
        return None if version is None else str(version)

    def sleep(self, seconds: float) -> None:
        """``time.sleep``."""
        time.sleep(seconds)

    def clock(self) -> float:
        """``time.monotonic``."""
        return time.monotonic()


def _log(message: str) -> None:
    print(f"[deploy] {message}", file=sys.stderr, flush=True)


def _check_color(color: str) -> None:
    if color not in COLORS:
        raise ValueError(f"unknown color {color!r}, expected one of {COLORS}")


def idle_color(active: str) -> str:
    """The color that does not serve traffic.

    Args:
        active: The active color, ``"blue"`` or ``"green"``.

    Returns:
        The other color.

    Raises:
        ValueError: ``active`` is not a known color.
    """
    _check_color(active)
    return "green" if active == "blue" else "blue"


def render_active_conf(color: str) -> str:
    """Content of ``active.conf``: the Nginx upstream pointing at ``color``.

    Args:
        color: The color to serve.

    Returns:
        An ``upstream crediscore_active`` block (included by nginx.conf).

    Raises:
        ValueError: ``color`` is not a known color.
    """
    _check_color(color)
    return (
        "# Written by crediscore.deploy.blue_green: do not edit by hand.\n"
        "upstream crediscore_active {\n"
        f"    server api-{color}:{API_CONTAINER_PORT};\n"
        "}\n"
    )


def read_active_color(state_dir: Path) -> str:
    """Active color recorded in ``state_dir``, blue when there is none yet.

    Args:
        state_dir: The ``deploy/state`` folder.

    Returns:
        ``"blue"`` or ``"green"``.

    Raises:
        ValueError: The state file holds something else.
    """
    path = state_dir / COLOR_FILE
    if not path.is_file():
        return DEFAULT_ACTIVE
    color = path.read_text(encoding="utf-8").strip()
    _check_color(color)
    return color


def resolve_ports(environ: Mapping[str, str], dotenv: Mapping[str, str]) -> Ports:
    """Host ports: ``environ`` wins over ``dotenv``, which wins over defaults.

    Args:
        environ: The process environment.
        dotenv: Values read from the repo's ``.env``.

    Returns:
        The resolved ports.
    """

    def pick(name: str) -> int:
        raw = environ.get(name) or dotenv.get(name)
        return int(raw) if raw else DEFAULT_PORTS[name]

    return Ports(
        blue=pick("API_BLUE_PORT"),
        green=pick("API_GREEN_PORT"),
        nginx=pick("API_PORT"),
    )


def _positive_int(raw: str) -> str:
    if not raw.isdigit() or int(raw) < 1:
        raise argparse.ArgumentTypeError(f"not a positive version number: {raw!r}")
    return str(int(raw))


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    """Command-line arguments (exit 2 on bad ones).

    Args:
        argv: Arguments without the program name; ``None`` = ``sys.argv``.

    Returns:
        ``version`` (str), ``root`` (Path), ``timeout`` (float).
    """
    parser = argparse.ArgumentParser(
        description="Blue/Green switch of the CrediScore API to a registry version."
    )
    parser.add_argument(
        "--version",
        required=True,
        type=_positive_int,
        help="MLflow Model Registry version of 'crediscore' to deploy",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path.cwd(),
        help="repository root (docker-compose.yml, .env, deploy/state)",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=180.0,
        help="seconds to wait for the idle color to report the version",
    )
    return parser.parse_args(argv)


def _compose(root: Path, *args: str) -> list[str]:
    return [
        "docker",
        "compose",
        "--project-directory",
        str(root),
        "--profile",
        "serving",
        *args,
    ]


def _wait_for_version(
    runner: Runner, url: str, version: str, timeout_s: float, interval_s: float
) -> bool:
    deadline = runner.clock() + timeout_s
    last: str | None = None
    while True:
        last = runner.health(url)
        if last == version:
            return True
        if runner.clock() >= deadline:
            _log(f"{url} reported model_version={last!r}, expected {version!r}")
            return False
        runner.sleep(interval_s)


def _reload_nginx(cfg: DeployConfig, runner: Runner) -> int:
    return runner.run(
        _compose(cfg.root, "exec", "-T", "nginx", "nginx", "-s", "reload"), {}
    )


def deploy(cfg: DeployConfig, runner: Runner) -> int:
    """Switch the traffic to ``cfg.version`` on the idle color.

    Args:
        cfg: The resolved deployment settings.
        runner: Side effects (docker, HTTP, clock).

    Returns:
        0 if the traffic now goes to the new version, 1 otherwise (nothing
        switched, or the previous color restored).

    Raises:
        ValueError: The recorded active color is invalid.
    """
    active = read_active_color(cfg.state_dir)
    idle = idle_color(active)
    uri = f"models:/{MODEL_NAME}/{cfg.version}"
    _log(f"active={active}, deploying {uri} on {idle}")

    up = _compose(cfg.root, "up", "-d", "--no-deps", "--force-recreate", f"api-{idle}")
    code = runner.run(up, {"CREDISCORE_MODEL_URI": uri})
    if code != 0:
        _log(f"docker compose up api-{idle} failed (exit {code}); nothing switched")
        return 1

    idle_url = f"http://localhost:{cfg.ports.of(idle)}/health"
    if not _wait_for_version(
        runner, idle_url, cfg.version, cfg.timeout_s, cfg.interval_s
    ):
        _log(f"api-{idle} not healthy on v{cfg.version}; nothing switched")
        return 1

    conf_path = cfg.state_dir / CONF_FILE
    previous = (
        conf_path.read_text(encoding="utf-8")
        if conf_path.is_file()
        else render_active_conf(active)
    )
    cfg.state_dir.mkdir(parents=True, exist_ok=True)
    conf_path.write_text(render_active_conf(idle), encoding="utf-8", newline="\n")

    reloaded = _reload_nginx(cfg, runner) == 0
    nginx_url = f"http://localhost:{cfg.ports.nginx}/health"
    if reloaded and _wait_for_version(
        runner, nginx_url, cfg.version, cfg.verify_timeout_s, cfg.interval_s
    ):
        (cfg.state_dir / COLOR_FILE).write_text(
            idle + "\n", encoding="utf-8", newline="\n"
        )
        _log(f"switched: traffic -> api-{idle} (v{cfg.version})")
        return 0

    _log("switch failed (reload or check through nginx); rolling back")
    conf_path.write_text(previous, encoding="utf-8", newline="\n")
    if _reload_nginx(cfg, runner) != 0:
        _log("rollback reload failed: check nginx by hand")
    else:
        _log(f"rolled back: traffic -> api-{active}")
    return 1


def main(argv: list[str] | None = None, runner: Runner | None = None) -> int:
    """Command-line entry point.

    Args:
        argv: Arguments without the program name; ``None`` = ``sys.argv``.
        runner: Side effects; ``None`` = the real ``SystemRunner``.

    Returns:
        The exit code (0 switched, 1 failure).
    """
    args = parse_args(argv)
    root: Path = args.root.resolve()
    env_file = root / ".env"
    dotenv = (
        {k: v for k, v in dotenv_values(env_file).items() if v is not None}
        if env_file.is_file()
        else {}
    )
    cfg = DeployConfig(
        version=args.version,
        root=root,
        state_dir=root / STATE_DIR,
        ports=resolve_ports(os.environ, dotenv),
        timeout_s=args.timeout,
    )
    try:
        return deploy(cfg, runner if runner is not None else SystemRunner(root))
    except ValueError as exc:
        _log(f"invalid state: {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
