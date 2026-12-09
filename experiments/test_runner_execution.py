"""Runtime registration for paper workflows running in the host interpreter."""

import sys
from types import SimpleNamespace

import pytest

import main


@pytest.mark.parametrize(
    ("workflow", "module", "use_siblings", "register_neuralbench"),
    [
        ("nieuwland/word_history", "experiments.nieuwland", True, True),
        ("brain2qwerty/recording_contribution", "experiments.brain2qwerty", False, False),
        (
            "brain2qwerty/language_model_interaction",
            "experiments.brain2qwerty",
            False,
            False,
        ),
        ("kunz/instruction_transfer", "neuralfetch.studies.kunz2025", True, False),
    ],
)
def test_host_runtime(workflow, module, use_siblings, register_neuralbench, monkeypatch):
    imports = []

    def load(name):
        imports.append(name)
        return SimpleNamespace(run=lambda: None)

    monkeypatch.setattr(sys, "path", [])
    monkeypatch.setattr(main, "import_module", load)
    main.Step(workflow, "test", f"{module}:run", {}, []).execute()

    expected = [str(main.ROOT / f"{package}-repo") for package in main.CHECKOUT_PACKAGES]
    assert sys.path == (expected if use_siblings else [])
    assert imports == (["neuralbench", module] if register_neuralbench else [module])
