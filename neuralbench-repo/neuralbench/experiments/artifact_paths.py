"""Read saved experiment outputs and accept arguments from older releases."""

from functools import wraps
from pathlib import Path


def existing_path(path, *alternative_names):
    """Prefer the requested path, then look for older names in the same directory."""
    path = Path(path)
    if path.exists():
        return path
    for name in alternative_names:
        alternative = path.parent / name
        if alternative.exists():
            return alternative
    return path


def renamed_path(path, current_name, *old_names):
    """Resolve a known filename in either direction, respecting custom filenames."""
    path = Path(path)
    if path.name in (current_name, *old_names):
        return existing_path(path, current_name, *old_names)
    return path


def renamed_keyword(old, new):
    """Accept a former keyword while exposing the new name in the function signature."""

    def decorate(function):
        @wraps(function)
        def wrapped(*args, **kwargs):
            if old in kwargs:
                if new in kwargs:
                    raise TypeError(
                        f"Use only one of {new!r} and its former name {old!r}"
                    )
                kwargs[new] = kwargs.pop(old)
            return function(*args, **kwargs)

        return wrapped

    return decorate
