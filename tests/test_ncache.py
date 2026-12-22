"""The cached read-only netCDF handles reopen a rewritten file and never
block a writer in the same process."""
import netCDF4 as nc

from mpas_stat.core import ncache


def _write(path, value):
    ncache.close_all()
    with nc.Dataset(path, "w") as ds:
        ds.createDimension("x", 1)
        ds.createVariable("v", "f8", ("x",))[:] = value


def test_reuse_and_reopen(tmp_path):
    p = str(tmp_path / "a.nc")
    _write(p, 1.0)
    with ncache.open_nc(p) as ds1:
        assert float(ds1["v"][0]) == 1.0
    with ncache.open_nc(p) as ds2:
        assert ds2 is ds1 and ds2.isopen()
    _write(p, 2.0)  # writer drops the cached handle first
    with ncache.open_nc(p) as ds3:
        assert float(ds3["v"][0]) == 2.0
    ncache.close_all()
    assert not ds3.isopen()


def test_lru_limit(tmp_path, monkeypatch):
    monkeypatch.setattr(ncache, "MAX_OPEN", 2)
    paths = [str(tmp_path / f"{i}.nc") for i in range(3)]
    for i, p in enumerate(paths):
        _write(p, i)
    handles = []
    for p in paths:
        with ncache.open_nc(p) as ds:
            handles.append(ds)
    assert not handles[0].isopen() and handles[2].isopen()
    ncache.close_all()
