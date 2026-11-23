"""Make the simulator of this checkout the one that Python imports.

The environment code is a modified copy of highway-env in
``src_ray_version/highway-env``. It also imports ``utils.vehicle`` from
``src_ray_version``. A score is only tied to a Git commit if both come from
this checkout. A highway-env from PyPI, or an editable install that points to
another clone, would run different code without any error. This module
prevents that.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

SRC_ROOT = Path(__file__).resolve().parents[1]  # .../src_ray_version
SIM_ROOT = SRC_ROOT / "highway-env"             # modified highway-env


def _inside(path, root: Path) -> bool:
    try:
        Path(path).resolve().relative_to(root.resolve())
        return True
    except (ValueError, TypeError):
        return False


def ensure_simulator() -> None:
    """Put this checkout first on ``sys.path`` and verify the imports.

    :raises ImportError: if ``highway_env`` or ``utils`` come from another place.
    """
    # The simulator imports pygame. Evaluation needs no display.
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
    os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

    # SRC_ROOT goes first so that ``utils`` is src_ray_version/utils.
    for root in (SIM_ROOT, SRC_ROOT):
        text = str(root)
        while text in sys.path:
            sys.path.remove(text)
        sys.path.insert(0, text)

    for name, root in (("utils", SRC_ROOT), ("highway_env", SIM_ROOT)):
        loaded = sys.modules.get(name)
        location = getattr(loaded, "__file__", None) or next(iter(getattr(loaded, "__path__", [])), None)
        if loaded is not None and not _inside(location, root):
            raise ImportError(
                f"'{name}' was already imported from {location}. The benchmark needs the copy in {root}. "
                "Import 'benchmark' before any other module that imports the simulator."
            )

    import highway_env  # noqa: F401  (registers the base environment IDs)
    import utils.vehicle  # noqa: F401

    for module, root in ((highway_env, SIM_ROOT), (utils.vehicle, SRC_ROOT)):
        if not _inside(module.__file__, root):
            raise ImportError(
                f"'{module.__name__}' resolved to {module.__file__}, outside this checkout ({root}). "
                "Remove the other installation from this Python environment, or use a clean one."
            )
