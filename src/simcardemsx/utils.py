import gc
import importlib.util
import sys
import traceback
from collections.abc import Callable
from pathlib import Path
from typing import TypeVar

from mpi4py import MPI

T = TypeVar("T")


def on_rank0(comm: MPI.Comm, function: Callable[[], T]) -> T:
    """``function()`` called on rank 0 of ``comm`` alone, and its value on every rank;
    collective.

    For work whose result must not depend on the number of processes, or that writes
    files. The value is pickled, so it must hold no dolfinx or PETSc object. The
    broadcast is also the barrier: no rank returns before the files are in place. If rank
    0 fails it raises its own error and every other rank ``RuntimeError`` (``SystemExit``
    for a ``SystemExit``), so none waits for a rank that has left.
    """
    if comm.size == 1:
        return function()
    if comm.rank == 0:
        try:
            value = function()
        except BaseException as error:
            comm.bcast((None, repr(error), isinstance(error, SystemExit)), root=0)
            raise
        comm.bcast((value, None, False), root=0)
        return value
    value, message, leaving = comm.bcast(None, root=0)
    if message is not None:
        raise (SystemExit if leaving else RuntimeError)(f"Rank 0 failed: {message}")
    return value


def run_collectively(main: Callable[[], object], comm: MPI.Comm = MPI.COMM_WORLD) -> None:
    """Call a script's ``main()`` so that it neither hangs nor leaves a rank behind.

    On one process this is ``main()``. Under MPI, destroying a PETSc object is
    collective, and one held in a reference cycle is destroyed when Python's cyclic
    garbage collector finds it, which each rank does at another point: in the middle of
    another collective call, or at the interpreter's exit, where the ranks then wait for
    each other forever. So the automatic collector is off while ``main()`` runs, and
    every rank collects once after it. An error ``main()`` does not catch is printed and
    ends the processes of every rank (``Abort``), since the others may be waiting for the
    one that failed. ``SystemExit`` is left to every rank.
    """
    if comm.size == 1:
        main()
        return
    gc.disable()
    try:
        main()
    except SystemExit:
        raise
    except BaseException:
        traceback.print_exc()
        sys.stderr.flush()
        comm.Abort(1)
    gc.collect()


def load_module_from_path(module_name: str, file_path: Path):
    """Cleanly loads a Python file as a module without sys.path hacks."""
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    assert spec is not None, f"Could not load module {module_name} from {file_path}"
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None, f"Could not load module {module_name} from {file_path}"
    spec.loader.exec_module(module)
    return module
