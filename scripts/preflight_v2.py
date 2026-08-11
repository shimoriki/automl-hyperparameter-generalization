#!/usr/bin/env python
"""Validate the v2 environment and experiment profiles without running SA."""

from __future__ import annotations

import ast
import importlib
import itertools
import os
import platform
from pathlib import Path
import subprocess
import sys


REPO = Path(__file__).resolve().parent.parent
VENV_PYTHON = REPO / ".venv" / "bin" / "python"
BOOTSTRAP_GUARD = "AAC_V2_PREFLIGHT_BOOTSTRAPPED"


def _bootstrap_and_reexec(reason: str) -> None:
    """Create or repair the Linux environment, then restart this command."""
    if os.environ.get("AAC_V2_NO_BOOTSTRAP") == "1":
        print(f"PREFLIGHT NEEDS SETUP: {reason}.\nRun: bash slurm/setup_env.sh",
              file=sys.stderr)
        raise SystemExit(2)
    if os.environ.get(BOOTSTRAP_GUARD) == "1":
        print(f"PREFLIGHT SETUP FAILED: {reason} remains after setup.",
              file=sys.stderr)
        raise SystemExit(2)

    print(f"PREFLIGHT: {reason}; running environment setup...", flush=True)
    env = dict(os.environ)
    env[BOOTSTRAP_GUARD] = "1"
    completed = subprocess.run(
        ["bash", str(REPO / "slurm" / "setup_env.sh")],
        cwd=REPO,
        env=env,
        check=False,
    )
    if completed.returncode != 0 or not VENV_PYTHON.is_file():
        print("PREFLIGHT SETUP FAILED. Run: bash slurm/setup_env.sh",
              file=sys.stderr)
        raise SystemExit(completed.returncode or 2)
    os.execve(
        str(VENV_PYTHON),
        [str(VENV_PYTHON), str(Path(__file__).resolve()), *sys.argv[1:]],
        env,
    )


# The Linux VM is the authoritative v2 environment. Enter it before importing
# project dependencies so a bare system Python produces an actionable error.
if platform.system() != "Windows":
    if not VENV_PYTHON.is_file():
        _bootstrap_and_reexec(".venv/bin/python is missing")
    if Path(sys.executable).absolute().parent != VENV_PYTHON.absolute().parent:
        os.execv(str(VENV_PYTHON),
                 [str(VENV_PYTHON), str(Path(__file__).resolve()), *sys.argv[1:]])

try:
    import yaml
except ModuleNotFoundError as exc:
    if platform.system() != "Windows":
        _bootstrap_and_reexec(f"dependency {exc.name!r} is missing")
    print(f"PREFLIGHT NEEDS SETUP: dependency {exc.name!r} is missing.",
          file=sys.stderr)
    raise SystemExit(2) from None

sys.path.insert(0, str(REPO / "src"))

try:
    from aac_tsp.naming_v2 import run_id_v2
    from aac_tsp.postprocess_v2 import CHECKPOINT_FRACTIONS, TEST_METRICS
    from aac_tsp.resampling_v2 import RESAMPLINGS_V2, build_resampling_plan_v2
    from aac_tsp.runner_v2 import OPTIMIZERS_V2, PRIMARY_TEST_FAMILY_V2, RunConfigV2
    from aac_tsp.space_v2 import (active_param_columns, build_configspace,
                                  config_from_mapping, optuna_suggest_v2)
except ModuleNotFoundError as exc:
    if platform.system() != "Windows":
        _bootstrap_and_reexec(f"dependency {exc.name!r} is missing")
    print(f"PREFLIGHT NEEDS SETUP: dependency {exc.name!r} is missing.",
          file=sys.stderr)
    raise SystemExit(2) from None


# These totals catch accidental changes to the published experiment grids
# without copying every profile value into Python. YAML remains authoritative.
PROFILE_EXPECTATIONS = {
    "overtuning_500_instances_5seeds": (560, 50_000),
    "overtuning_500_instances_5seeds_smoke": (32, 2_000),
    "overtuning_2000": (2_016, 10_000),
    "overtuning_2000_smoke": (48, 500),
    "bovsrs_resampling_signal": (192, None),
    "bovsrs_resampling_train_sizes": (576, 5_000),
    "bovsrs_resampling_train_sizes_smoke": (48, 500),
    "bovsrs_resampling_conditions": (512, None),
    "bovsrs_resampling_smoke": (16, None),
    "bovsrs_signal": (48, None),
    "bovsrs_generalization_check": (48, None),
    "bovsrs_conditions": (480, None),
    "bovsrs_conditions_smoke": (16, None),
}


class _FixedTrial:
    """Small Optuna stand-in used only to inspect requested parameters."""

    def __init__(self):
        self.names: list[str] = []

    def suggest_float(self, name, low, high, **kwargs):
        self.names.append(name)
        defaults = {
            "initial_temperature": 10.0,
            "cooling_rate": 0.95,
            "min_temperature": 1e-3,
            "reheat_factor": 0.1,
        }
        return defaults.get(name, (low + high) / 2)

    def suggest_int(self, name, low, high, **kwargs):
        self.names.append(name)
        return max(low, min(high, 2))

    def suggest_categorical(self, name, choices):
        self.names.append(name)
        defaults = {"init_method": "random", "restart_strategy": "fresh",
                    "use_reheat": "no"}
        return defaults.get(name, choices[0])


def _conditions(cfg: dict) -> list[dict]:
    if "conditions" in cfg:
        return cfg["conditions"]
    spaces = cfg.get("config_spaces", [cfg.get("config_space", "full")])
    return [
        {"train_family": family, "train_size": size, "config_space": space}
        for family, size, space in itertools.product(
            cfg["train_families"], cfg["train_sizes"], spaces
        )
    ]


def _check_profiles(errors: list[str]) -> None:
    for name, (expected_runs, expected_budget) in PROFILE_EXPECTATIONS.items():
        path = REPO / "configs" / f"{name}.yaml"
        if not path.is_file():
            errors.append(f"missing profile: {path}")
            continue

        cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
        optimizers = cfg.get("optimizers", [])
        resamplings = cfg.get("resamplings", [cfg.get("resampling", "full_train")])
        seeds = cfg.get("seeds", list(range(cfg.get("n_seeds", 0))))
        conditions = _conditions(cfg)

        unknown_optimizers = set(optimizers) - set(OPTIMIZERS_V2)
        unknown_resamplings = set(resamplings) - set(RESAMPLINGS_V2)
        if unknown_optimizers:
            errors.append(f"{name}: unsupported optimizers {sorted(unknown_optimizers)}")
        if unknown_resamplings:
            errors.append(f"{name}: unsupported resamplings {sorted(unknown_resamplings)}")
        if len(seeds) != len(set(seeds)):
            errors.append(f"{name}: duplicate seeds")

        identities = [
            (c["train_family"], int(c["train_size"]), c["config_space"])
            for c in conditions
        ]
        if len(identities) != len(set(identities)):
            errors.append(f"{name}: duplicate conditions")

        count = len(optimizers) * len(resamplings) * len(conditions) * len(seeds)
        if count != expected_runs:
            errors.append(f"{name}: expands to {count}, expected {expected_runs}")

        train_pool = int(cfg.get("dataset_train_pool", 150))
        test_pool = int(cfg.get("dataset_test_pool", 100))
        if identities and max(size for _, size, _ in identities) > train_pool:
            errors.append(f"{name}: train_size exceeds dataset_train_pool={train_pool}")
        if int(cfg.get("test_size", 100)) > test_pool:
            errors.append(f"{name}: test_size exceeds dataset_test_pool={test_pool}")

        run_ids = {
            run_id_v2(optimizer, family, size, seed, space, resampling)
            for optimizer in optimizers
            for resampling in resamplings
            for family, size, space in identities
            for seed in seeds
        }
        if len(run_ids) != count:
            errors.append(f"{name}: run IDs collide ({len(run_ids)} for {count} runs)")

        if expected_budget is not None:
            budgets = {
                int(c.get("n_trials", cfg.get("n_trials", 0)))
                * int(c["train_size"])
                * int(c.get("solver_repeats", cfg.get("solver_repeats", 1)))
                for c in conditions
            }
            if budgets != {expected_budget}:
                errors.append(f"{name}: SA-call caps are {sorted(budgets)}, "
                              f"expected only {expected_budget}")

        if count == expected_runs:
            budget_text = f", {expected_budget} SA calls" if expected_budget else ""
            print(f"OK profile {name}: {count} runs{budget_text}")


def _check_space(errors: list[str]) -> None:
    full_trial = _FixedTrial()
    optuna_suggest_v2(full_trial, "full")
    move_names = {"p_swap", "p_insert", "p_2opt", "p_oropt"}
    if not move_names.issubset(full_trial.names) or len(active_param_columns("full")) != 15:
        errors.append("full Optuna space no longer exposes all 15 parameters")

    trial = _FixedTrial()
    cfg = optuna_suggest_v2(trial, "large_fixed_2opt")
    moves = (cfg.p_swap, cfg.p_insert, cfg.p_2opt, cfg.p_oropt)
    if moves != (0.0, 0.0, 1.0, 0.0):
        errors.append(f"Optuna fixed-2opt move weights are {moves!r}")
    active = active_param_columns("large_fixed_2opt")
    if move_names.intersection(trial.names) or move_names.intersection(active) or len(active) != 11:
        errors.append("Optuna fixed-2opt space is not the expected 11 parameters")

    mapping = {name: value for name, value in cfg.as_dict().items()
               if name not in move_names}
    mapped = config_from_mapping(mapping, "large_fixed_2opt")
    if (mapped.p_swap, mapped.p_insert, mapped.p_2opt, mapped.p_oropt) != moves:
        errors.append("mapping view does not restore pure 2-opt weights")

    try:
        fixed_cs = set(build_configspace(0, "large_fixed_2opt").keys())
        full_cs = set(build_configspace(0, "full").keys())
    except ImportError as exc:
        if platform.system() == "Windows":
            print(f"WARN ConfigSpace unavailable on Windows: {exc}")
        else:
            errors.append(f"ConfigSpace unavailable: {exc}")
    else:
        if move_names.intersection(fixed_cs) or len(fixed_cs) != 11:
            errors.append("SMAC fixed-2opt space is not the expected 11 parameters")
        if not move_names.issubset(full_cs) or len(full_cs) != 15:
            errors.append("SMAC full space no longer exposes all 15 parameters")
        print("OK search-space views: Optuna, mapping, and ConfigSpace agree")


def _check_environment(errors: list[str]) -> None:
    for module in ("numpy", "pandas", "scipy", "yaml", "optuna", "numba"):
        try:
            importlib.import_module(module)
        except ImportError as exc:
            errors.append(f"missing Python dependency {module}: {exc}")
    for module in ("ConfigSpace", "smac"):
        try:
            importlib.import_module(module)
        except ImportError as exc:
            if platform.system() == "Windows":
                print(f"WARN {module} unavailable on Windows: {exc}")
            else:
                errors.append(f"missing v2 dependency {module}: {exc}")

    data_dir = Path(os.environ.get("DATA_DIR", "/local/rohit/datasets/tsp"))
    n_cities = int(os.environ.get("DATASET_N_CITIES", "50"))
    train_pool = int(os.environ.get("DATASET_TRAIN_POOL", "150"))
    test_pool = int(os.environ.get("DATASET_TEST_POOL", "100"))
    best_known = data_dir / "best_known" / "best_known.csv"
    pools = [
        data_dir / "instances" / f"{family}_{n_cities}_{role}.npz"
        for family in ("uniform", "clustered", "mixed")
        for role in ("train", "test")
    ]
    files = [best_known, *pools]
    if not all(path.is_file() and os.access(path, os.R_OK) for path in files):
        print(f"WARN TSP dataset missing/incomplete at {data_dir}; launcher will generate it")
        return

    import numpy as np
    import pandas as pd

    expected_rows = 3 * (train_pool + test_pool)
    try:
        references = pd.read_csv(best_known)
        pool_sizes = []
        for pool in pools:
            with np.load(pool, allow_pickle=False) as data:
                pool_sizes.append(len(data["ids"]))
    except (OSError, KeyError, ValueError, pd.errors.ParserError) as exc:
        errors.append(f"could not validate dataset at {data_dir}: {exc}")
        return

    if (len(references) != expected_rows
            or references["instance_id"].nunique() != expected_rows):
        errors.append(f"best-known table at {best_known} is incomplete")
    expected_sizes = [train_pool, test_pool] * 3
    if pool_sizes != expected_sizes:
        errors.append(f"instance-pool sizes are {pool_sizes}, expected {expected_sizes}")
    if not errors:
        print(f"OK complete TSP dataset at {data_dir} ({expected_rows} references)")


def _check_budget(errors: list[str]) -> None:
    cfg = RunConfigV2("random", "mixed", 25, 120, 0,
                      config_space="large_fixed_2opt", solver_repeats=1)
    if cfg.total_budget_calls != 3_000:
        errors.append(f"budget invariant failed: {cfg.total_budget_calls} != 3000")

    expected_calls = {"holdout": 5, "cv5": 25, "repeated_cv5": 75}
    train_ids = [f"train_{i}" for i in range(25)]
    for method in RESAMPLINGS_V2:
        calls = build_resampling_plan_v2(train_ids, method, 0).calls_per_config(1)
        if calls < 1 or (method in expected_calls and calls != expected_calls[method]):
            errors.append(f"resampling plan {method} costs {calls} calls")

    if PRIMARY_TEST_FAMILY_V2 != "mixed":
        errors.append("v2 primary test family must remain mixed")
    print("OK budget and resampling invariants")


def _check_workflow(errors: list[str]) -> None:
    required = (
        "EXPERIMENT_V2.md",
        "scripts/main_v2.py",
        "scripts/create_experiments_v2.py",
        "scripts/check_v2_completion.py",
        "slurm/setup_env.sh",
        "slurm/run_local.sh",
        "slurm/submit_all.sh",
    )
    for relative in required:
        if not (REPO / relative).is_file():
            errors.append(f"missing workflow file: {relative}")

    required_metrics = {"final_test_cost", "auc_test", "abs_generalization_gap",
                        "final_relative_overtuning"}
    missing_metrics = required_metrics - set(TEST_METRICS)
    if missing_metrics:
        errors.append(f"analysis metrics missing: {sorted(missing_metrics)}")
    if tuple(CHECKPOINT_FRACTIONS) != (0.25, 0.50, 0.75, 1.00):
        errors.append(f"budget checkpoints changed: {CHECKPOINT_FRACTIONS}")

    runner_path = REPO / "src" / "aac_tsp" / "runner_v2.py"
    runner = runner_path.read_text(encoding="utf-8")
    tree = ast.parse(runner, filename=str(runner_path))
    tell_calls = [
        node for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "tell"
    ]
    if not tell_calls:
        errors.append("runner has no configurator feedback calls")
    for call in tell_calls:
        names = {node.id.lower() for node in ast.walk(call) if isinstance(node, ast.Name)}
        if any("test" in name for name in names):
            errors.append(f"test value reaches configurator feedback on line {call.lineno}")
    if not any(
        isinstance(call.func.value, ast.Name)
        and call.func.value.id == "study"
        and len(call.args) >= 2
        and isinstance(call.args[1], ast.Name)
        and call.args[1].id == "cost"
        for call in tell_calls
    ):
        errors.append("Optuna no longer receives the validation-only `cost`")

    reference_tokens = (
        "reference_config_v2(cfg.config_space)",
        '"relative_overtuning_reference": "shared_default"',
        "reference_entry = evaluator.evaluate(reference_config)",
    )
    for token in reference_tokens:
        if token not in runner:
            errors.append(f"shared overtuning reference contract missing {token!r}")

    setup = (REPO / "slurm" / "setup_env.sh").read_text(encoding="utf-8")
    if any(line.strip().startswith("sudo ") for line in setup.splitlines()):
        errors.append("setup_env.sh contains an executable sudo command")
    if "python3 -m virtualenv .venv" not in setup:
        errors.append("setup_env.sh lost its rootless virtualenv fallback")

    active_files = (
        "src/aac_tsp/runner.py", "src/aac_tsp/runner_v2.py",
        "scripts/main.py", "scripts/main_v2.py",
        "scripts/create_experiments.py", "scripts/create_experiments_v2.py",
        "scripts/run_final.sh", "slurm/run_local.sh", "slurm/submit_all.sh",
    )
    for relative in active_files:
        if "/local/anmol" in (REPO / relative).read_text(encoding="utf-8"):
            errors.append(f"stale VM path in {relative}")

    ignored = {
        line.strip().lstrip("\ufeff")
        for line in (REPO / ".gitignore").read_text(encoding="utf-8").splitlines()
    }
    for entry in (".venv/", "venv/", "*.egg-info/", "data/", "results/", "logs/"):
        if entry not in ignored:
            errors.append(f"generated path is not ignored: {entry}")

    print("OK workflow and optimizer-isolation invariants")


def main() -> int:
    errors: list[str] = []
    _check_profiles(errors)
    _check_environment(errors)
    _check_space(errors)
    _check_budget(errors)
    _check_workflow(errors)

    if errors:
        print("\nPREFLIGHT FAILED")
        for error in errors:
            print(f"  - {error}")
        return 1
    print("\nPREFLIGHT PASSED: v2 profiles are ready; no experiment was run")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
