"""Select and run the paper's experiments from settings/experiment.yaml."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from collections.abc import Collection
from dataclasses import asdict, dataclass
from importlib import import_module
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType
from typing import Any

ROOT = Path(__file__).resolve().parent
STAGES = ("download", "setup", "train", "val", "test", "analysis")
FORMER_PARAMETERS = {
    ("eeg/image/frozen_embedding_cpu_profile", "manifest"): "trials_file",
    ("fmri/response_encoding", "manifest"): "story_inputs",
}
FIELD = re.compile(r"\{([A-Za-z_]\w*)\}")


def import_workflow(module: str) -> ModuleType:
    """Load a checkout workflow without importing the host's NeuralBench runtime."""
    # The Brain2Qwerty interpreter supplies its own NeuroAI dependencies. Expose
    # only the lightweight experiments package before importing a stage's code.
    if "experiments" not in sys.modules:
        source = str(ROOT / "neuralbench-repo" / "neuralbench")
        sys.path.insert(0, source)
        try:
            import_module("experiments")
        finally:
            sys.path.remove(source)
    return import_module(module)


def read_catalog(path: Path) -> dict[str, Any]:
    """Read one experiment catalog, reporting duplicate keys with their line number."""
    try:
        import yaml
    except ImportError as error:
        raise ValueError(
            "Install PyYAML in the Python environment running main.py"
        ) from error

    class CatalogLoader(yaml.SafeLoader):
        def construct_mapping(self, node, deep=False):
            values = super().construct_mapping(node, deep=deep)
            if len(values) != len(node.value):
                raise ValueError(
                    f"Duplicate YAML key at {path}:{node.start_mark.line + 1}"
                )
            return values

    try:
        catalog = yaml.load(path.read_text(encoding="utf-8"), Loader=CatalogLoader)
    except yaml.YAMLError as error:
        raise ValueError(f"Invalid experiment YAML in {path}: {error}") from error
    if not isinstance(catalog, dict):
        raise ValueError(f"{path}: expected a catalog mapping")
    allowed = {"experiments", "select", "datasets", "stages", "tracking"}
    unknown = set(catalog).difference(allowed)
    if unknown:
        keys = ", ".join(sorted(map(repr, unknown)))
        raise ValueError(f"{path}: unknown top-level catalog keys: {keys}")
    if not isinstance(catalog.get("experiments"), dict):
        raise ValueError(f"{path}: expected an 'experiments' mapping")
    return catalog


def selection(names: str | list[str], available: Collection[str]) -> set[str]:
    """Resolve one or more names against the available experiments or datasets."""
    names = [names] if isinstance(names, str) else names
    if names == ["all"]:
        return set(available)
    unknown = set(names).difference(available)
    if unknown:
        raise ValueError(f"Unknown selection: {', '.join(sorted(unknown))}")
    return set(names)


def resolve(value: Any, parameters: dict, missing: set[str]) -> Any:
    """Substitute experiment parameters while retaining numeric and list argument types."""
    if isinstance(value, list):
        return [resolve(item, parameters, missing) for item in value]
    if isinstance(value, dict):
        return {key: resolve(item, parameters, missing) for key, item in value.items()}
    if not isinstance(value, str):
        return value

    def parameter(match):
        name = match[1]
        if name not in parameters:
            raise ValueError(f"Undefined parameter {match[0]}")
        if parameters[name] is None:
            missing.add(name)
            return match[0]
        return parameters[name]

    field = FIELD.fullmatch(value)
    if field:
        return parameter(field)
    return FIELD.sub(lambda match: str(parameter(match)), value)


@dataclass
class Step:
    """One scientific function call after expanding the experiment configuration.

    Attributes
    ----------
    experiment : str
        Workflow ID in the selected catalog.
    stage : str
        Stage or inseparable group of stages, such as ``train+val+test``.
    call : str
        Python module and function, separated by a colon.
    args : dict
        Named function arguments for this participant, fold or condition.
    missing : list of str
        Parameters that still need values before this step can run.
    python : str or None
        Interpreter for this function, inherited from its workflow unless the
        catalog entry specifies its own environment.
    metrics : tuple of str
        Paths to scalar measurements in the scientific function's returned dictionary.
    """

    experiment: str
    stage: str
    call: str
    args: dict[str, Any]
    missing: list[str]
    python: str | None = None
    metrics: tuple[str, ...] = ()

    def execute(self, *, tracked: bool = False) -> dict:
        """Invoke the scientific callable in its configured environment."""
        if self.python:
            local = ROOT / Path(self.python).expanduser()
            candidate = (
                str(local)
                if os.path.dirname(self.python) or local.exists()
                else self.python
            )
            interpreter = shutil.which(candidate)
            if interpreter is None:
                raise ValueError(
                    f"{self.experiment} ({self.stage}): cannot find an executable "
                    f"Python interpreter for {self.python!r}"
                )
            command = [
                str(Path(interpreter).absolute()),
                str(ROOT / "main.py"),
                "--call",
                self.call,
                "--args",
                json.dumps(self.args),
            ]
            environment = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
            if tracked:
                with TemporaryDirectory() as directory:
                    report = Path(directory) / "metrics.json"
                    subprocess.run(
                        command + ["--report", str(report), json.dumps(self.metrics)],
                        cwd=ROOT,
                        env=environment,
                        check=True,
                    )
                    return json.loads(report.read_text())
            subprocess.run(command, cwd=ROOT, env=environment, check=True)
            return {}
        result = invoke(self.call, self.args)
        if tracked:
            return import_workflow("experiments.tracking").summarize_result(
                result, self.metrics
            )
        return {}


def invoke(target: str, arguments: dict[str, Any]) -> Any:
    """Import a selected experiment at execution time and pass its named arguments."""
    module, name = target.split(":")
    if module.partition(".")[0] in {
        "neuralbench",
        "neuralfetch",
        "neuralset",
        "neuraltrain",
    }:
        siblings = [
            str(ROOT / f"{p}-repo")
            for p in ("neuralbench", "neuralset", "neuralfetch", "neuraltrain")
        ]
        sys.path[:0] = [path for path in siblings if path not in sys.path]
    function = (
        import_workflow(module)
        if module.startswith("experiments.")
        else import_module(module)
    )
    for part in name.split("."):
        function = getattr(function, part)
    return function(**arguments)


def apply_overrides(selected: dict[str, dict], overrides: list[str]) -> None:
    """Set named parameters on a single selected workflow for this invocation.

    Parameters
    ----------
    selected : dict
        Workflows after applying the experiment and dataset selections.
    overrides : list of str
        Repeated ``KEY=VALUE`` arguments. Each value is parsed as YAML, so
        ``participants=[T12]`` binds a list and ``seed=33`` binds an integer.
    """
    if not overrides:
        return
    if len(selected) != 1:
        raise ValueError("--set requires exactly one selected experiment")
    import yaml

    name, experiment = next(iter(selected.items()))
    parameters = dict(experiment.get("parameters", {}))
    for assignment in overrides:
        key, separator, raw = assignment.partition("=")
        if not separator or not key or not raw.strip():
            raise ValueError(f"--set expects KEY=VALUE, got {assignment!r}")
        if key not in parameters:
            replacement = FORMER_PARAMETERS.get((name, key))
            if replacement not in parameters:
                raise ValueError(f"{name}: unknown parameter {key!r}")
            key = replacement
        try:
            value = yaml.safe_load(raw)
            json.dumps(value, allow_nan=False)
        except (yaml.YAMLError, TypeError, ValueError) as error:
            raise ValueError(f"Invalid value for --set {key}: {raw!r}") from error
        parameters[key] = value
    experiment["parameters"] = parameters


def plan(selected: dict[str, dict], stages: set[str]) -> tuple[list[Step], list[str]]:
    """Expand selected stages into calls without importing datasets or model libraries.

    Parameters
    ----------
    selected : dict
        Mapping from workflow ID to its configured dataset, phases and parameters.
    stages : set of str
        Phases enabled by the caller or exact joint operation names such as
        ``train+val``. An exact name selects only that operation.

    Returns
    -------
    steps : list of Step
        Calls in catalog order, including repeated operations for each configured axis.
    conflicts : list of str
        Joint stages only partially selected by the caller.
    """
    steps = []
    conflicts = []
    exact = {stage for stage in stages if "+" in stage}
    unmatched = exact.copy()
    for name, experiment in selected.items():
        parameters = {
            "dataset": experiment["dataset"],
            **experiment.get("parameters", {}),
        }
        covered = set()
        partial = {}
        for stage, entries in experiment.items():
            if stage in {"dataset", "parameters", "recovery", "python"}:
                continue
            phases = set(stage.split("+"))
            if phases.difference(STAGES):
                raise ValueError(f"{name}: unknown stage {stage}")
            if stage not in exact and not phases.issubset(stages):
                partial[stage] = phases.intersection(stages)
                continue
            unmatched.discard(stage)
            covered.update(phases)
            for entry in entries if isinstance(entries, list) else [entries]:
                target = entry["call"]
                if target.count(":") != 1:
                    raise ValueError(f"{name}: expected module:function in {target!r}")
                axes = entry.get("foreach", {})
                if set(axes).intersection(parameters):
                    raise ValueError(f"{name}: foreach shadows a parameter")
                for values in product(*axes.values()):
                    bindings = {**parameters, **dict(zip(axes, values))}
                    missing = set()
                    args = resolve(entry.get("args", {}), bindings, missing)
                    interpreter = resolve(
                        entry.get("python", experiment.get("python")), bindings, missing
                    )
                    if interpreter is not None and not isinstance(interpreter, str):
                        raise ValueError(
                            f"{name}: python must resolve to an interpreter path"
                        )
                    metrics = entry.get("metrics", [])
                    if not isinstance(metrics, list) or any(
                        not isinstance(m, str) for m in metrics
                    ):
                        raise ValueError(f"{name}: metrics must list scalar result paths")
                    steps.append(
                        Step(
                            name,
                            stage,
                            target,
                            args,
                            sorted(missing),
                            interpreter,
                            tuple(metrics),
                        )
                    )
        # A shared phase can be satisfied by another complete operation, e.g.
        # the validation profile can run by itself alongside a train+val fit.
        for stage, requested_phases in partial.items():
            if requested_phases - covered:
                conflicts.append(f"{name}: select {stage} together")
    if unmatched:
        raise ValueError(
            f"No selected experiment defines: {', '.join(sorted(unmatched))}"
        )
    return steps, conflicts


def stage_selector(value: str) -> str:
    """Accept individual phases and exact catalog group names on the command line."""
    phases = value.split("+")
    if set(phases).difference(STAGES) or len(set(phases)) != len(phases):
        raise argparse.ArgumentTypeError(
            f"choose a phase from {', '.join(STAGES)} or a joint stage such as train+val"
        )
    return value


def main() -> None:
    """List, preview or execute the selected experiment stages."""
    if (
        sys.argv[1:2] == ["--call"]
        and sys.argv[3:4] == ["--args"]
        and (len(sys.argv) == 5 or (len(sys.argv) == 8 and sys.argv[5] == "--report"))
    ):
        result = invoke(sys.argv[2], json.loads(sys.argv[4]))
        if len(sys.argv) == 8:
            summary = import_workflow("experiments.tracking").summarize_result(
                result, json.loads(sys.argv[7])
            )
            Path(sys.argv[6]).write_text(json.dumps(summary, allow_nan=False))
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "settings/experiment.yaml")
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Override a parameter of one selected experiment (YAML value, repeatable)",
    )
    parser.add_argument(
        "--experiment", nargs="+", action="extend", help="Experiment IDs or all"
    )
    parser.add_argument("--dataset", nargs="+", action="extend", help="Filter by dataset")
    parser.add_argument(
        "--stage",
        nargs="+",
        action="extend",
        type=stage_selector,
        help="Select complete operations by phase (download, setup, train, val, test, analysis), "
        "or give an exact joint stage such as train+val",
    )
    parser.add_argument("--json", action="store_true", help="Print the resolved plan")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--list", action="store_true", help="List experiment IDs and datasets"
    )
    mode.add_argument("--execute", action="store_true", help="Run the selected stages")
    args = parser.parse_args()
    try:
        catalog = read_catalog(args.config)
        experiments = catalog["experiments"]
        requested = args.experiment or catalog.get("select", "all")
        names = selection(requested, experiments)
        datasets = {
            k: v["dataset"] if isinstance(v["dataset"], list) else [v["dataset"]]
            for k, v in experiments.items()
        }
        data = selection(
            args.dataset or catalog.get("datasets", "all"),
            {item for group in datasets.values() for item in group},
        )
        selected = {
            k: v
            for k, v in experiments.items()
            if k in names and data.intersection(datasets[k])
        }
        if not selected:
            raise ValueError("No experiments matched the selection")
        apply_overrides(selected, args.set)
        if args.list:
            rows = {k: datasets[k] for k in selected}
            if args.json:
                print(json.dumps(rows, indent=2))
            else:
                for name, dataset in rows.items():
                    print(f"{name}  {', '.join(dataset)}")
            return
        flags = catalog.get("stages", {})
        if set(flags).difference(STAGES) or any(
            type(v) is not bool for v in flags.values()
        ):
            raise ValueError("stages must map stage names to true or false")
        stages = set(args.stage or [k for k in STAGES if flags.get(k, True)])
        steps, conflicts = plan(selected, stages)
        recovery = [
            name
            for name, item in selected.items()
            if item.get("recovery") and requested in ("all", ["all"])
        ]
        if args.json:
            planned = [
                {k: v for k, v in asdict(s).items() if k != "metrics" or v} for s in steps
            ]
            print(
                json.dumps(
                    {
                        "experiments": list(selected),
                        "steps": planned,
                        "conflicts": conflicts,
                        "recovery": recovery,
                    },
                    indent=2,
                )
            )
        elif not args.execute:
            for name in selected:
                print(name)
                for stage, target in dict.fromkeys(
                    (s.stage, s.call) for s in steps if s.experiment == name
                ):
                    print(f"  {stage}  {target}")
            for conflict in conflicts:
                print(conflict)
            if recovery:
                print(
                    "Select recovery workflows explicitly to execute: "
                    + ", ".join(recovery)
                )
        if args.execute:
            if conflicts:
                raise ValueError("\n".join(conflicts))
            steps = [step for step in steps if step.experiment not in recovery]
            for step in steps:
                if step.missing:
                    raise ValueError(
                        f"{step.experiment}: set {', '.join(step.missing)} before execution"
                    )
            if not steps:
                raise ValueError("The selection has no executable stages")
            os.chdir(ROOT)
            tracking = catalog.get("tracking", {})
            if tracking.get("mlflow", False):
                tracker = import_workflow("experiments.tracking").ExperimentTracker(
                    tracking
                )
                tracker.execute(steps, datasets)
            else:
                for step in steps:
                    print(
                        f"{step.experiment}  {step.stage}  {step.call}",
                        file=sys.stderr,
                        flush=True,
                    )
                    step.execute()
    except (OSError, ValueError, KeyError) as error:
        parser.exit(2, f"main.py: {error}\n")


if __name__ == "__main__":
    main()
