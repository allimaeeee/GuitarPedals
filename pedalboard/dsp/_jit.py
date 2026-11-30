"""Optional numba JIT.

``jit`` compiles a function with numba if it is installed, and otherwise
returns the plain Python function unchanged (slow for per-sample loops, but
numerically identical).  Set ``PEDALBOARD_NO_NUMBA=1`` to force the fallback
path, which the tests do to check that both paths agree.
"""
import os

HAVE_NUMBA = False
if os.environ.get("PEDALBOARD_NO_NUMBA", "") != "1":
    try:
        import numba  # noqa: F401

        HAVE_NUMBA = True
    except Exception:  # pragma: no cover
        HAVE_NUMBA = False


def jit(fn):
    if HAVE_NUMBA:
        import numba

        return numba.njit(cache=True, nogil=True)(fn)
    return fn
