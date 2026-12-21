"""A ``python`` tool next to a machine's actions (``CUABackend(python=...)``): the agent works something out in code
(where a ball comes down, from the readout's position and velocity) instead of in its head. The code runs in a fresh
isolated interpreter (``python -I``) in an empty temporary directory, with a time limit and, on Linux, memory and CPU
limits; what it prints comes back. It is not a security sandbox: run untrusted models only where that is acceptable."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import time

from ..tools import ToolSpec

SPEC = ToolSpec(
    "python", "Run Python 3 code (the standard library and numpy) and get what it prints back; nothing carries over between calls.",
    {"type": "object", "properties": {"code": {"type": "string", "description": "The code; print the results you need."}},
     "required": ["code"]})


ONE_THREAD = {k: "1" for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")}  # (OpenBLAS sizes its buffers
# by the cores: on a 288-core GH200 node numpy cannot even start under the memory limit)


def _limits(mem_mb: int, cpu_s: int):
    def apply():
        try:
            import resource
            resource.setrlimit(resource.RLIMIT_AS, (mem_mb << 20, mem_mb << 20))
            resource.setrlimit(resource.RLIMIT_CPU, (cpu_s, cpu_s))
        except (ImportError, ValueError, OSError):  # (macOS refuses RLIMIT_AS: the time limit still holds)
            pass
    return apply


def run(code: str, timeout_s: float = 5.0, max_out: int = 4000, mem_mb: int = 2048) -> tuple[str, bool, float]:
    """(what it printed, whether it failed, how long it took in ms)."""
    t0 = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="ig-python-") as d:
        try:
            p = subprocess.run([sys.executable, "-I", "-c", code], cwd=d, capture_output=True, text=True, timeout=timeout_s,
                               stdin=subprocess.DEVNULL, env={"PATH": os.environ.get("PATH", ""), "HOME": d, **ONE_THREAD},
                               preexec_fn=_limits(mem_mb, int(timeout_s) + 1) if os.name == "posix" else None)
            out, failed = (p.stdout + p.stderr).strip(), p.returncode != 0
        except subprocess.TimeoutExpired:
            out, failed = f"Error: the code ran longer than {timeout_s:g} s", True
    if len(out) > max_out:
        out = out[:max_out] + f"\n... ({len(out) - max_out} more characters)"
    return out or "(nothing printed)", failed, (time.monotonic() - t0) * 1000
