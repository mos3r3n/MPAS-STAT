"""Cached read-only netCDF handles for the graphics stages.

Opening a statistics file costs far more than reading from it: netCDF4
walks every group and variable on open, and a file with several domains,
channels and cloud situations has hundreds of them. The graphics readers
ask the same file for one (variable, domain, statistic) at a time, so
reopening it on every request dominated the run time. :func:`open_nc`
keeps a small LRU of open handles instead.

A handle is reused only while the file's (mtime, size, inode) stays the
same, so a file rewritten by a later statistics run is reopened. Handles
belong to the process that opened them: after a fork the child starts
with an empty cache and never touches the parent's HDF5 handles.
"""
import atexit
import os
from collections import OrderedDict
from contextlib import contextmanager

import netCDF4 as nc

__all__ = ["open_nc", "close_all"]

MAX_OPEN = 64

_cache = OrderedDict()
_owner = os.getpid()


def _signature(path):
    st = os.stat(path)
    return (st.st_mtime_ns, st.st_size, st.st_ino)


def close_all():
    """Close every cached handle (call before forking worker processes)."""
    global _owner
    if os.getpid() != _owner:
        _cache.clear()
        _owner = os.getpid()
        return
    while _cache:
        _, (_, ds) = _cache.popitem(last=False)
        try:
            ds.close()
        except Exception:
            pass


@contextmanager
def open_nc(path):
    """Read-only ``netCDF4.Dataset`` for ``path``, reused across calls.

    Use as ``with open_nc(path) as ds:``; leaving the block does not close
    the handle. Callers must not close it, nor change its masking settings.
    """
    global _owner
    if os.getpid() != _owner:
        _cache.clear()
        _owner = os.getpid()
    key = os.path.abspath(path)
    sig = _signature(key)
    hit = _cache.get(key)
    if hit is not None and hit[0] == sig and hit[1].isopen():
        _cache.move_to_end(key)
        ds = hit[1]
    else:
        if hit is not None:
            _cache.pop(key)
            try:
                hit[1].close()
            except Exception:
                pass
        ds = nc.Dataset(key, "r")
        _cache[key] = (sig, ds)
        while len(_cache) > MAX_OPEN:
            _, (_, old) = _cache.popitem(last=False)
            try:
                old.close()
            except Exception:
                pass
    yield ds


atexit.register(close_all)
