import sys

import torch


def maybe_compile(module: torch.nn.Module, enabled: bool, name: str = "model") -> torch.nn.Module:
    """Compile `module` in place with torch.compile when enabled (opt-in; off = unchanged behaviour).

    Compiles ``module.forward`` in place, so state_dict keys stay unchanged (no ``_orig_mod.``
    prefix) and checkpoints stay compatible with uncompiled code. nn.Module.compile() is not
    used: with torch 2.4-2.7 it silently stays eager (Dynamo skips the frame; checked 2026-12-11).
    """
    if not enabled:
        return module
    ver = tuple(int(x) for x in torch.__version__.split("+")[0].split(".")[:2])
    if ver < (2, 2) or (sys.version_info >= (3, 12) and ver < (2, 4)):
        raise RuntimeError(f"--compile needs torch>=2.4 on Python 3.12 (have torch {torch.__version__}, "
                           f"Python {sys.version.split()[0]}); use the *-t25 env")
    module.forward = torch.compile(module.forward)
    print(f"[compile] torch.compile enabled for {name}", flush=True)
    return module
