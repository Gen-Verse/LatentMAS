"""Method registry.

A *method* is anything with ``run_batch(items) -> List[dict]``. Registering it makes it available to ``run.py`` (``--method NAME``)
and to ``launch.py`` without editing either of them.

Adding a method:
    1. create ``methods/my_method.py`` with the class;
    2. at the bottom of that file register a builder::

           from .registry import register_method

           def _add_args(parser):                    # optional: flags that only this method needs
               parser.add_argument("--my_ratio", type=float, default=0.5)

           @register_method("my_method", add_args=_add_args, description="one line")
           def _build(model, args):
               return MyMethod(model, ratio=args.my_ratio, args=args)

    3. done: ``python run.py --method my_method ...`` and ``launch.py --set method=my_method --set extra.my_ratio=0.25``.

Every module in this package is imported by :func:`discover`, so no import list needs to be maintained.
"""
import argparse
import importlib
import pkgutil
from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional


@dataclass(frozen=True)
class MethodSpec:
    name: str
    build: Callable[[Any, argparse.Namespace], Any]            # (ModelWrapper, parsed args) -> object with run_batch(items)
    add_args: Optional[Callable[[argparse.ArgumentParser], None]] = None
    description: str = ""


METHODS: Dict[str, MethodSpec] = {}


def register_method(name: str, *, add_args=None, description: str = ""):
    def deco(build):
        if name in METHODS:
            raise ValueError(f"method '{name}' is already registered")
        METHODS[name] = MethodSpec(name=name, build=build, add_args=add_args, description=description)
        return build
    return deco


def discover() -> Dict[str, MethodSpec]:
    """Import every module of the ``methods`` package so that their ``@register_method`` calls run."""
    pkg = importlib.import_module(__package__)
    for mod in pkgutil.iter_modules(pkg.__path__):
        if mod.name != "registry":
            importlib.import_module(f"{__package__}.{mod.name}")
    return METHODS
