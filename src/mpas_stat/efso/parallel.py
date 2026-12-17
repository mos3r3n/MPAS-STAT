"""Parallel sums over independent work items: MPI ranks, processes on one
node, or both."""

import multiprocessing
import os
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np

_CONTEXT = None             # set before the workers are forked, so large arrays are shared


def _single_thread_blas():
    """One BLAS thread per worker, if threadpoolctl is installed."""
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(1)
    except ImportError:
        pass


def _call(func, items):
    return func(_CONTEXT, items)


def _add(total, part):
    if total is None:
        return [np.array(a) for a in part]
    for a, b in zip(total, part):
        a += b
    return total


class Runner:
    """Splits items over MPI ranks and over ``n_processes`` per rank.

    MPI is used when the program is started with ``mpiexec`` and mpi4py is
    installed. Nothing else in the package needs to know.
    """

    def __init__(self, n_processes=1):
        self.comm, self.rank, self.size = None, 0, 1
        self.n_processes = max(1, int(n_processes))
        launched = any(name in os.environ for name in
                       ("PMI_RANK", "PMIX_RANK", "OMPI_COMM_WORLD_RANK", "MPI_LOCALRANKID", "PALS_RANKID"))
        if launched:
            try:
                from mpi4py import MPI
            except ImportError as error:
                raise ImportError("Started with MPI, but mpi4py is not installed") from error
            if MPI.COMM_WORLD.size > 1:
                self.comm, self.rank, self.size = MPI.COMM_WORLD, MPI.COMM_WORLD.rank, MPI.COMM_WORLD.size

    def sum(self, func, context, items):
        """``func(context, items_subset)`` returns a list of arrays; the
        result is their sum over all subsets, on every rank."""
        mine = list(items)[self.rank::self.size]
        total, error = None, None
        try:
            # An empty share still has to return arrays of the right shape.
            parts = [mine[i::self.n_processes] for i in range(self.n_processes)]
            parts = [part for part in parts if part] or [[]]
            if len(parts) == 1:
                total = _add(None, func(context, parts[0]))
            else:
                total = self._pool(func, context, parts)
        except Exception as exc:                    # every rank must learn of a failure
            if self.comm is None:
                raise
            error = f"rank {self.rank}: {type(exc).__name__}: {exc}"
        if self.comm is not None:
            errors = [e for e in self.comm.allgather(error) if e]
            if errors:
                raise RuntimeError("; ".join(errors))
            from mpi4py import MPI
            for a in total:
                flat = a.reshape(-1)
                for lo in range(0, flat.size, 2**27):       # stay below MPI's 32-bit counts
                    self.comm.Allreduce(MPI.IN_PLACE, flat[lo:lo + 2**27], op=MPI.SUM)
        return total

    def _pool(self, func, context, parts):
        global _CONTEXT
        _CONTEXT = context
        total = None
        try:
            with warnings.catch_warnings():
                # The parent has only BLAS threads, which are idle here.
                warnings.filterwarnings("ignore", message=".*multi-threaded.*fork.*")
                with ProcessPoolExecutor(len(parts), mp_context=multiprocessing.get_context("fork"),
                                         initializer=_single_thread_blas) as pool:
                    for part in pool.map(_call, [func] * len(parts), parts):
                        total = _add(total, part)
        finally:
            _CONTEXT = None
        return total
