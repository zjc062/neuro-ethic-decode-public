"""Import the pinned MindEye2 diffusion backend from its installed SGM package."""

import sys
from importlib import import_module
from threading import Lock
from types import ModuleType


class _CheckoutImport(ModuleType):
    def __getattr__(self, name):
        canonical = self.__name__.removeprefix("generative_models.")
        return getattr(import_module(canonical), name)


_IMPORT_LOCK = Lock()
_TEMPORAL_AE_IMPORTS = (
    "generative_models.sgm.modules.diffusionmodules.model",
    "generative_models.sgm.modules.diffusionmodules.openaimodel",
    "generative_models.sgm.modules.video_attention",
    "generative_models.sgm.util",
)


def load_sgm() -> ModuleType:
    """Load the installed diffusion backend used by the two MindEye2 generators.

    The released wheel installs ``sgm``. Its temporal autoencoder imports four
    modules by their checkout names while ``sgm`` itself is initializing. The
    aliases below forward each imported object to the canonical wheel module.

    Returns
    -------
    types.ModuleType
        The installed ``sgm`` package.
    """
    with _IMPORT_LOCK:
        previous = {
            name: sys.modules[name]
            for name in _TEMPORAL_AE_IMPORTS
            if name in sys.modules
        }
        try:
            for name in _TEMPORAL_AE_IMPORTS:
                sys.modules[name] = _CheckoutImport(name)
            return import_module("sgm")
        finally:
            for name in _TEMPORAL_AE_IMPORTS:
                sys.modules.pop(name, None)
            sys.modules.update(previous)
