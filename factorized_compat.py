"""
Import this before `scene` / `gaussian_renderer` when Kerbl's compiled CUDA extensions
(simple_knn, diff_gaussian_rasterization) are not installed, e.g. on a Windows laptop.

The upstream package __init__ files import those extensions even though the v2 factorized
model and its PyTorch renderer never use them. When an extension is missing we register a
placeholder module whose attributes raise a clear error if anything actually calls them.
When the real extensions are installed (e.g. on a Linux GPU machine) nothing is changed.
"""
import importlib
import sys
import types


def _placeholder(modname):
    mod = types.ModuleType(modname)

    def __getattr__(attr):
        if attr.startswith("__"):            # keep introspection (inspect, pickle, ...) working
            raise AttributeError(attr)

        def _missing(*args, **kwargs):
            raise ImportError(f"{modname}.{attr} is a placeholder: the compiled extension is not "
                              f"installed. The v2 factorized pipeline does not need it.")
        return _missing
    mod.__getattr__ = __getattr__
    return mod


def install():
    for pkg, sub in (("simple_knn", "simple_knn._C"), ("diff_gaussian_rasterization", None)):
        try:
            importlib.import_module(sub or pkg)
        except ImportError:
            sys.modules[pkg] = _placeholder(pkg)
            if sub:
                sys.modules[sub] = _placeholder(sub)
                setattr(sys.modules[pkg], "_C", sys.modules[sub])


install()
