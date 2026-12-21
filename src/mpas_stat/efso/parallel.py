"""Parallel sums over independent work items: MPI ranks, processes on one
node, or both."""

import mmap
import multiprocessing
import os
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np

_STATE = None               # set before the workers are forked, so that they share it


def _single_thread_blas():
    """One BLAS thread per worker, if threadpoolctl is installed."""
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(1)
    except ImportError:
        pass


def _call(i):
    func, context, parts, arrays = _STATE
    func(context, parts[i], arrays[i])


def _shared_array(shape):
    """Zeros in memory that forked processes share."""
    size = int(np.prod(shape)) * 8
    return np.frombuffer(mmap.mmap(-1, max(size, 8)), dtype=np.float64, count=size // 8).reshape(shape)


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

    def sum(self, func, context, items, shapes, separate=False):
        """Sum over all items, on every rank.

        ``func(context, subset, out)`` adds the contribution of some items to
        the arrays ``out`` (of ``shapes``, initially zero). With ``separate``
        every item writes only its own part of the arrays, so the processes
        of a rank can share one copy.
        """
        mine = list(items)[self.rank::self.size]
        arrays, error = None, None
        try:
            parts = [mine[i::self.n_processes] for i in range(self.n_processes)]
            parts = [part for part in parts if part]
            if len(parts) < 2:
                arrays = [np.zeros(shape) for shape in shapes]
                if parts:
                    func(context, parts[0], arrays)
            else:
                arrays = self._fork(func, context, parts, shapes, separate)
        except Exception as exc:                    # every rank must learn of a failure
            if self.comm is None:
                raise
            error = f"rank {self.rank}: {type(exc).__name__}: {exc}"
        if self.comm is not None:
            errors = [e for e in self.comm.allgather(error) if e]
            if errors:
                raise RuntimeError("; ".join(errors))
            from mpi4py import MPI
            for a in arrays:
                flat = a.reshape(-1)
                for lo in range(0, flat.size, 2**27):       # stay below MPI's 32-bit counts
                    self.comm.Allreduce(MPI.IN_PLACE, flat[lo:lo + 2**27], op=MPI.SUM)
        return arrays

    def _fork(self, func, context, parts, shapes, separate):
        """Run the parts in forked processes that write to shared memory, so
        that neither the context nor the results are copied between them."""
        global _STATE
        first = [_shared_array(shape) for shape in shapes]
        arrays = [first if separate or i == 0 else [_shared_array(shape) for shape in shapes]
                  for i in range(len(parts))]
        _STATE = (func, context, parts, arrays)
        try:
            with warnings.catch_warnings():
                # The parent has only BLAS threads, which are idle here.
                warnings.filterwarnings("ignore", message=".*multi-threaded.*fork.*")
                with ProcessPoolExecutor(len(parts), mp_context=multiprocessing.get_context("fork"),
                                         initializer=_single_thread_blas) as pool:
                    list(pool.map(_call, range(len(parts))))
        finally:
            _STATE = None
        if not separate:
            for other in arrays[1:]:
                for a, b in zip(first, other):
                    a += b
        return first
