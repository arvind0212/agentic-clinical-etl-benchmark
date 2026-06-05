from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from src.utils.config import (
    project_root,
    resolve_from_root,
    synthea_override_properties,
    synthea_run_script,
    vendor_synthea_dir,
)


def _normalize_modules(modules: list[str]) -> list[str]:
    normalized: list[str] = []
    for module in modules:
        module = module.strip()
        if not module:
            continue
        if module.lower().endswith(".json"):
            module = module[:-5]
        normalized.append(module)
    return normalized


def _default_java_home() -> Path | None:
    env_home = os.environ.get("JAVA_HOME")
    if env_home:
        return Path(env_home)
    candidate = Path("/usr/lib/jvm/java-21-openjdk-amd64")
    if candidate.exists():
        return candidate
    return None


def _default_gradle_user_home() -> Path:
    return project_root() / ".gradle"


def _synthea_version() -> str | None:
    repo = vendor_synthea_dir()
    head = repo / ".git" / "HEAD"
    if not head.exists():
        return None
    try:
        ref = head.read_text(encoding="utf-8").strip()
    except OSError:
        return None
    if ref.startswith("ref:"):
        ref_path = repo / ".git" / ref.split(" ", 1)[1].strip()
        if ref_path.exists():
            try:
                return ref_path.read_text(encoding="utf-8").strip()
            except OSError:
                return None
        return None
    return ref


def build_synthea_command(
    *,
    population: int | None = None,
    seed: int | None = None,
    modules: list[str] | None = None,
    modules_dir: Path | None = None,
    config_file: Path | None = None,
    output_dir: Path | None = None,
    years_of_history: int | None = None,
    extra_config: list[str] | None = None,
    state: str | None = None,
    city: str | None = None,
) -> list[str]:
    args: list[str] = []

    if seed is not None:
        args.extend(["-s", str(seed)])
    if population is not None:
        args.extend(["-p", str(population)])

    if modules:
        normalized = _normalize_modules(modules)
        if normalized:
            args.extend(["-m", os.pathsep.join(normalized)])

    if modules_dir is not None:
        args.extend(["-d", str(modules_dir)])

    if config_file is not None:
        args.extend(["-c", str(config_file)])

    if output_dir is not None:
        args.append(f"--exporter.baseDirectory={output_dir}")

    if years_of_history is not None:
        args.append(f"--exporter.years_of_history={years_of_history}")

    if extra_config:
        for item in extra_config:
            if "=" not in item:
                raise ValueError(f"Invalid --set value '{item}', expected key=value")
            args.append(f"--{item}")

    if state:
        args.append(state)
        if city:
            args.append(city)

    return args


def run_synthea(
    *,
    population: int | None = None,
    seed: int | None = None,
    modules: list[str] | None = None,
    modules_dir: Path | None = None,
    config_file: Path | None = None,
    output_dir: Path | None = None,
    years_of_history: int | None = None,
    extra_config: list[str] | None = None,
    state: str | None = None,
    city: str | None = None,
    dry_run: bool = False,
    java_home: Path | None = None,
    gradle_user_home: Path | None = None,
    disable_gradle_daemon: bool = True,
) -> list[str]:
    run_script = synthea_run_script()
    if not run_script.exists():
        raise FileNotFoundError(f"Synthea runner not found: {run_script}")

    output_dir_resolved = output_dir
    if output_dir_resolved is not None:
        output_dir_resolved = resolve_from_root(output_dir_resolved)
        output_dir_resolved.mkdir(parents=True, exist_ok=True)

    args = build_synthea_command(
        population=population,
        seed=seed,
        modules=modules,
        modules_dir=modules_dir,
        config_file=config_file,
        output_dir=output_dir_resolved,
        years_of_history=years_of_history,
        extra_config=extra_config,
        state=state,
        city=city,
    )

    cmd = [str(run_script), *args]
    if os.name != "nt" and not os.access(run_script, os.X_OK):
        cmd = ["sh", str(run_script), *args]

    if dry_run:
        return cmd

    env = os.environ.copy()
    if gradle_user_home is not None:
        gradle_user_home.mkdir(parents=True, exist_ok=True)
        env["GRADLE_USER_HOME"] = str(gradle_user_home)

    if java_home is not None:
        env["JAVA_HOME"] = str(java_home)
        env["PATH"] = f"{java_home / 'bin'}{os.pathsep}{env.get('PATH', '')}"

    gradle_opts = env.get("GRADLE_OPTS", "").strip()
    gradle_flags: list[str] = []
    if gradle_opts:
        gradle_flags.append(gradle_opts)
    if disable_gradle_daemon:
        gradle_flags.append("-Dorg.gradle.daemon=false")
    if java_home is not None:
        gradle_flags.append(f"-Dorg.gradle.java.home={java_home}")
    if gradle_flags:
        env["GRADLE_OPTS"] = " ".join(gradle_flags).strip()

    subprocess.run(cmd, cwd=vendor_synthea_dir(), check=True, env=env)
    return cmd


def _parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Synthea with project defaults.")
    parser.add_argument("--population", type=int, default=None, help="Population size.")
    parser.add_argument("--seed", type=int, default=None, help="Random seed.")
    parser.add_argument(
        "--modules",
        type=str,
        default=None,
        help="Comma-separated module names or paths (omit .json).",
    )
    parser.add_argument(
        "--modules-dir",
        type=str,
        default=None,
        help="Local modules directory path (passed to Synthea -d).",
    )
    parser.add_argument(
        "--config-file",
        type=str,
        default=str(synthea_override_properties()),
        help="Path to Synthea properties override file.",
    )
    parser.add_argument(
        "--no-config-file",
        action="store_true",
        help="Do not pass a config file to Synthea.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="data/raw/synthea",
        help="Output base directory for Synthea exports.",
    )
    parser.add_argument(
        "--run-id",
        type=str,
        default=None,
        help="Optional run identifier (if provided, used as a subdirectory under output-dir).",
    )
    parser.add_argument(
        "--years-of-history",
        type=int,
        default=None,
        help="Years of history to keep in exported records.",
    )
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        help="Additional config setting as key=value (repeatable).",
    )
    parser.add_argument(
        "--java-home",
        type=str,
        default=None,
        help="JAVA_HOME to use when running Gradle/Synthea.",
    )
    parser.add_argument(
        "--gradle-user-home",
        type=str,
        default=None,
        help="GRADLE_USER_HOME to isolate Gradle caches.",
    )
    parser.add_argument(
        "--use-daemon",
        action="store_true",
        help="Allow the Gradle daemon (default is disabled).",
    )
    parser.add_argument("--state", type=str, default=None, help="State name.")
    parser.add_argument("--city", type=str, default=None, help="City name.")
    parser.add_argument("--dry-run", action="store_true", help="Print command only.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv or sys.argv[1:])

    config_file = None
    if not args.no_config_file and args.config_file:
        config_file = resolve_from_root(args.config_file)
        if not config_file.exists():
            raise FileNotFoundError(f"Config file not found: {config_file}")

    modules: list[str] | None = None
    if args.modules:
        modules = [m.strip() for m in args.modules.split(",") if m.strip()]

    java_home = None
    if args.java_home:
        java_home = resolve_from_root(args.java_home)
    else:
        java_home = _default_java_home()

    gradle_user_home = None
    if args.gradle_user_home:
        gradle_user_home = resolve_from_root(args.gradle_user_home)
    else:
        gradle_user_home = _default_gradle_user_home()

    output_dir = resolve_from_root(args.output_dir) if args.output_dir else None
    run_id = args.run_id or datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
    if output_dir is not None:
        output_dir = output_dir / run_id

    cmd = run_synthea(
        population=args.population,
        seed=args.seed,
        modules=modules,
        modules_dir=resolve_from_root(args.modules_dir) if args.modules_dir else None,
        config_file=config_file,
        output_dir=output_dir,
        years_of_history=args.years_of_history,
        extra_config=args.set,
        state=args.state,
        city=args.city,
        dry_run=args.dry_run,
        java_home=java_home,
        gradle_user_home=gradle_user_home,
        disable_gradle_daemon=not args.use_daemon,
    )

    if args.dry_run:
        print(" ".join(cmd))
    else:
        if output_dir is not None:
            meta = {
                "run_id": run_id,
                "timestamp_utc": datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"),
                "seed": args.seed,
                "population": args.population,
                "years_of_history": args.years_of_history,
                "modules": modules or [],
                "synthea_version": _synthea_version(),
            }
            (output_dir / "synthea_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
