import gc
import io
import random
import re
import string
import sys
import tempfile
import urllib
import urllib.request
import weakref

import numpy as np
import pytest
from packaging import version
from pytest import raises, warns

import h5netcdf
from h5netcdf import legacyapi
from h5netcdf.core import (
    NOT_A_VARIABLE,
    CompatibilityError,
    VLType,
)
from h5netcdf.tests import (
    has_netCDF4,
    requires_h5py,
    requires_h5py_ge_3_7_0,
    requires_h5py_ros3,
    requires_h5pyd,
    requires_netCDF4,
    requires_netCDF4_ge_1_7_0,
    requires_pyfive,
)

remote_h5 = ("http:", "hdf5:")
python_version = version.parse(".".join(map(str, sys.version_info[:3])))


def get_hdf5_module(resource):
    """Return the correct h5py module based on the input resource."""
    if isinstance(resource, str) and resource.startswith(remote_h5):
        return pytest.importorskip("h5pyd")
    else:
        return pytest.importorskip("h5py")


def get_backend_module(resource):
    """Return the correct h5py module based on the input resource."""
    return pytest.importorskip(resource)


def string_to_char(arr):
    """Like nc4.stringtochar, but faster and more flexible."""
    # ensure the array is contiguous
    arr = np.array(arr, copy=False, order="C")
    kind = arr.dtype.kind
    if kind not in ["U", "S"]:
        raise ValueError("argument must be a string")
    return arr.reshape(arr.shape + (1,)).view(kind + "1")


def array_equal(a, b):
    a, b = map(np.array, (a[...], b[...]))
    if a.shape != b.shape:
        return False
    try:
        return np.allclose(a, b)
    except TypeError:
        return (a == b).all()


_char_array = string_to_char(np.array(["a", "b", "c", "foo", "bar", "baz"], dtype="S"))

_string_array = np.array(
    [["foobar0", "foobar1", "foobar3"], ["foofoofoo", "foofoobar", "foobarbar"]]
)

_vlen_string = "foo"


def is_h5py_char_working(tmp_netcdf, name):
    if isinstance(tmp_netcdf, (str, io.BufferedRandom, io.BytesIO)):
        h5 = get_hdf5_module(tmp_netcdf)
        # https://github.com/Unidata/netcdf-c/issues/298
        with h5.File(tmp_netcdf, "r") as ds:
            return is_h5py_char_working(ds, name)
    v = tmp_netcdf[name]
    try:
        assert array_equal(v, _char_array)
        return True
    except Exception as e:
        if re.match("^Can't read data", e.args[0]):
            return False
        else:
            raise


def write_legacy_netcdf(tmp_netcdf, write_module, format="NETCDF4", unlimited_size=1):
    ds = write_module.Dataset(tmp_netcdf, mode="w", format=format)
    intf = np.int64 if ds.data_model == "NETCDF4" else np.int32

    ds.setncattr("global", intf(42))
    ds.other_attr = "yes"
    ds.createDimension("x", 4)
    ds.createDimension("y", 5)
    ds.createDimension("z", 6)
    ds.createDimension("string3", 3)
    ds.createDimension("unlimited", None)

    if ds.data_model == "NETCDF4":
        # In the CLASSIC format, only one unlimited dimension is allowed
        ds.createDimension("empty", 0)

    v = ds.createVariable("foo", float, ("x", "y"), chunksizes=(4, 5), zlib=True)
    v[...] = 1
    v.setncattr("units", "meters")

    v = ds.createVariable("y", intf, ("y",), fill_value=intf(-1))
    v[:4] = np.arange(4)

    v = ds.createVariable("z", "S1", ("z", "string3"), fill_value=b"X")
    v[...] = _char_array

    v = ds.createVariable("scalar", np.float32, ())
    v[...] = 2.0

    # test creating a scalar with compression option (with should be ignored)
    v = ds.createVariable("intscalar", intf, (), zlib=6, fill_value=None)
    v[...] = 2

    v = ds.createVariable("foo_unlimited", float, ("x", "unlimited"))
    if unlimited_size:
        v[:, :unlimited_size] = 1

    with raises(
        (h5netcdf.CompatibilityError, TypeError),
        match=r"(?i)(boolean dtypes are not a supported NetCDF feature|illegal primitive data type)",
    ):
        ds.createVariable("boolean", np.bool_, ("x"))

    ds.createDimension("mismatched_dim", 1)
    ds.createVariable("mismatched_dim", intf, ())

    if ds.data_model == "NETCDF4":
        g = ds.createGroup("subgroup")
        v = g.createVariable("subvar", np.int32, ("x",))
        v[...] = np.arange(4.0)

        g.createDimension("y", 10)
        g.createVariable("y_var", float, ("y",))

        v = ds.createVariable("var_len_str", str, ("x"))
        v[0] = "foo"
        v[1] = "barfoo"

        enum_dict = dict(one=1, two=2, three=3, missing=255)
        enum_type = ds.createEnumType(np.uint8, "enum_t", enum_dict)
        v = ds.createVariable(
            "enum_var",
            enum_type,
            ("x",),
            fill_value=enum_dict["missing"],
        )
        v[0:3] = [1, 2, 3]

    ds.close()


def write_h5netcdf(tmp_netcdf, compression="gzip", format="NETCDF4", unlimited_size=0):
    ds = h5netcdf.File(tmp_netcdf, mode="w", format=format)
    intf = np.int64 if ds.data_model == "NETCDF4" else np.int32
    ds.attrs["global"] = intf(42)
    ds.attrs["other_attr"] = "yes"

    if ds.data_model == "NETCDF4_CLASSIC":
        with raises(
            CompatibilityError,
            match="Only one unlimited dimension allowed",
        ):
            ds.dimensions = {"x": 4, "y": 5, "z": 6, "unlimited": None, "empty": 0}

    ds.dimensions = {"x": 4, "y": 5, "z": 6, "unlimited": None}

    if ds.data_model == "NETCDF4":
        ds.dimensions["empty"] = 0

    if ds.data_model == "NETCDF4_CLASSIC":
        with raises(
            CompatibilityError,
            match="Only one unlimited dimension allowed in the NETCDF4_CLASSIC format.",
        ):
            ds.dimensions["empty"] = 0

        with raises(CompatibilityError, match=r"int64 \(CLASSIC\) dtypes"):
            ds.attrs["int64_attr"] = 42

    v = ds.create_variable(
        "foo", ("x", "y"), float, chunks=(4, 5), compression=compression, shuffle=True
    )
    v[...] = 1
    v.attrs["units"] = "meters"

    remote_file = isinstance(tmp_netcdf, str) and tmp_netcdf.startswith(remote_h5)
    if not remote_file:
        v = ds.create_variable("y", ("y",), intf, fillvalue=intf(-1))
        v[:4] = np.arange(4)

    v = ds.create_variable("z", ("z", "string3"), data=_char_array, fillvalue=b"X")

    v = ds.create_variable("scalar", data=np.float32(2.0))

    v = ds.create_variable("intscalar", data=intf(2))

    v = ds.create_variable("foo_unlimited", ("x", "unlimited"), float)
    # Leave the empty case intentional; the new API does not resize on write.
    if unlimited_size:
        ds.resize_dimension("unlimited", unlimited_size)
        v[...] = 1

    with raises((h5netcdf.CompatibilityError, TypeError)):
        ds.create_variable("boolean", data=True)

    ds.dimensions["mismatched_dim"] = 1
    ds.create_variable("mismatched_dim", dtype=intf)
    ds.flush()

    if ds.data_model == "NETCDF4":
        g = ds.create_group("subgroup")
        v = g.create_variable("subvar", ("x",), np.int32)
        v[...] = np.arange(4.0)
        with raises(AttributeError):
            v.attrs["_Netcdf4Dimid"] = -1

        g.dimensions["y"] = 10
        g.create_variable("y_var", ("y",), float)
        g.flush()

        dt = ds._h5py.special_dtype(vlen=str)
        v = ds.create_variable("var_len_str", ("x",), dtype=dt)
        v[0] = _vlen_string
        v[1] = "barfoo"

        enum_dict = dict(one=1, two=2, three=3, missing=255)
        enum_type = ds.create_enumtype(np.uint8, "enum_t", enum_dict)
        v = ds.create_variable(
            "enum_var", ("x",), dtype=enum_type, fillvalue=enum_dict["missing"]
        )
        v[0:3] = [1, 2, 3]

    ds.close()


def read_legacy_netcdf(
    tmp_netcdf, read_module, write_module, backend="h5py", unlimited_size=None
):
    if read_module is legacyapi:
        ds = read_module.Dataset(tmp_netcdf, "r", backend=backend)
        assert backend == ds.backend
    else:
        ds = read_module.Dataset(tmp_netcdf, "r")

    intf = np.int64 if ds.data_model == "NETCDF4" else np.int32
    assert ds.ncattrs() == ["global", "other_attr"]
    assert ds.getncattr("global") == 42
    if write_module.__name__ != "netCDF4":
        # skip for now: https://github.com/Unidata/netcdf4-python/issues/388
        assert ds.other_attr == "yes"
    with raises(AttributeError, match="not found"):
        ds.does_not_exist
    dimensions = {
        "x",
        "y",
        "z",
        "empty",
        "string3",
        "mismatched_dim",
        "unlimited",
    }
    variables = {
        "enum_var",
        "foo",
        "y",
        "z",
        "intscalar",
        "scalar",
        "var_len_str",
        "foo_unlimited",
        "mismatched_dim",
    }
    if ds.data_model != "NETCDF4":
        assert set(ds.dimensions) == dimensions - {"empty"}
        assert set(ds.variables) == variables - {"enum_var", "var_len_str"}
    else:
        assert set(ds.dimensions) == dimensions
        assert set(ds.variables) == variables

    if unlimited_size is None:
        unlimited_size = 0 if write_module is h5netcdf else 1
    v = ds.variables["foo_unlimited"]
    assert v.dimensions == ("x", "unlimited")
    assert v.shape == (4, unlimited_size)
    assert ds.dimensions["unlimited"].isunlimited()
    np.testing.assert_array_equal(v[...], np.ones((4, unlimited_size)))

    if ds.data_model == "NETCDF4":
        assert set(ds.enumtypes) == {"enum_t"}
        assert set(ds.groups) == {"subgroup"}
        assert ds.parent is None
        v = ds.variables["foo"]
        assert array_equal(v, np.ones((4, 5)))
        assert v.dtype == float
        assert v.dimensions == ("x", "y")
        assert v.ndim == 2
        assert v.ncattrs() == ["units"]
        if write_module.__name__ != "netCDF4":
            assert v.getncattr("units") == "meters"
        assert tuple(v.chunking()) == (4, 5)

        # check for dict items separately
        # see https://github.com/h5netcdf/h5netcdf/issues/171
        filters = v.filters()
        assert filters["complevel"] == 4
        assert filters["fletcher32"] is False
        assert filters["shuffle"] is True
        assert filters["zlib"] is True

    v = ds.variables["y"]
    assert array_equal(v, np.r_[np.arange(4), [-1]])
    assert v.dtype == intf
    assert v.dimensions == ("y",)
    assert v.ndim == 1
    assert v.ncattrs() == ["_FillValue"]
    assert v.getncattr("_FillValue") == -1
    assert v.chunking() == "contiguous"

    # check for dict items separately
    # see https://github.com/h5netcdf/h5netcdf/issues/171
    filters = v.filters()
    assert filters["complevel"] == 0
    assert filters["fletcher32"] is False
    assert filters["shuffle"] is False
    assert filters["zlib"] is False

    ds.close()

    # Check the behavior if h5py. Cannot expect h5netcdf to overcome these
    # errors:
    if is_h5py_char_working(tmp_netcdf, "z"):
        ds = read_module.Dataset(tmp_netcdf, "r")
        v = ds.variables["z"]
        assert array_equal(v, _char_array)
        assert v.dtype == "S1"
        assert v.ndim == 2
        assert v.dimensions == ("z", "string3")
        assert v.ncattrs() == ["_FillValue"]
        assert v.getncattr("_FillValue") == b"X"
    else:
        ds = read_module.Dataset(tmp_netcdf, "r")

    v = ds.variables["scalar"]
    assert array_equal(v, np.array(2.0))
    assert v.dtype == "float32"
    assert v.ndim == 0
    assert v.dimensions == ()
    assert v.ncattrs() == []

    v = ds.variables["intscalar"]
    assert array_equal(v, np.array(2))
    assert v.dtype == intf
    assert v.ndim == 0
    assert v.dimensions == ()
    assert v.ncattrs() == []

    if ds.data_model == "NETCDF4":
        v = ds.variables["var_len_str"]
        assert v.dtype == str
        assert v[0] == _vlen_string

        v = ds.groups["subgroup"].variables["subvar"]
        assert ds.groups["subgroup"].parent is ds
        assert array_equal(v, np.arange(4.0))
        assert v.dtype == "int32"
        assert v.ndim == 1
        assert v.dimensions == ("x",)
        assert v.ncattrs() == []

        v = ds.groups["subgroup"].variables["y_var"]
        assert v.shape == (10,)
        assert "y" in ds.groups["subgroup"].dimensions

        enum_dict = dict(one=1, two=2, three=3, missing=255)
        enum_type = ds.enumtypes["enum_t"]
        assert enum_type.enum_dict == enum_dict
        v = ds.variables["enum_var"]
        assert array_equal(v, np.ma.masked_equal([1, 2, 3, 255], 255))

    ds.close()


def read_h5netcdf(
    tmp_netcdf, write_module, decode_vlen_strings, backend="h5py", unlimited_size=None
):
    remote_file = isinstance(tmp_netcdf, str) and tmp_netcdf.startswith(remote_h5)
    ds = h5netcdf.File(tmp_netcdf, "r", **decode_vlen_strings, backend=backend)
    intf = np.int64 if ds.data_model == "NETCDF4" else np.int32
    assert ds.name == "/"
    assert list(ds.attrs) == ["global", "other_attr"]
    assert ds.attrs["global"] == 42
    if write_module.__name__ != "netCDF4":
        # skip for now: https://github.com/Unidata/netcdf4-python/issues/388
        assert ds.attrs["other_attr"] == "yes"
    dimensions = {
        "x",
        "y",
        "z",
        "empty",
        "string3",
        "mismatched_dim",
        "unlimited",
    }
    variables = {
        "enum_var",
        "foo",
        "z",
        "intscalar",
        "scalar",
        "var_len_str",
        "foo_unlimited",
        "mismatched_dim",
    }

    # fix current failure of hsds/h5pyd
    if not remote_file:
        variables |= {"y"}

    if ds.data_model != "NETCDF4":
        assert set(ds.dimensions) == dimensions - {"empty"}
        assert set(ds.variables) == variables - {"enum_var", "var_len_str"}

    assert set(ds.variables) == variables

    if unlimited_size is None:
        unlimited_size = 0 if write_module is h5netcdf else 1
    v = ds["foo_unlimited"]
    assert v.dimensions == ("x", "unlimited")
    assert v.shape == (4, unlimited_size)
    assert ds.dimensions["unlimited"].isunlimited()
    np.testing.assert_array_equal(v[...], np.ones((4, unlimited_size)))

    assert ds.parent is None

    v = ds["foo"]
    assert v.name == "/foo"
    assert array_equal(v, np.ones((4, 5)))
    assert v.dtype == float
    assert v.dimensions == ("x", "y")
    assert v.ndim == 2
    assert list(v.attrs) == ["units"]
    if write_module.__name__ != "netCDF4":
        assert v.attrs["units"] == "meters"
    assert v.chunks == (4, 5)
    assert v.compression == "gzip"
    assert v.compression_opts == 4
    assert not v.fletcher32
    assert v.shuffle

    # fix current failure of hsds/h5pyd
    if not remote_file:
        v = ds["y"]
        assert array_equal(v, np.r_[np.arange(4), [-1]])
        assert v.dtype == intf
        assert v.dimensions == ("y",)
        assert v.ndim == 1
        assert list(v.attrs) == ["_FillValue"]
        assert v.attrs["_FillValue"] == -1
        if not remote_file:
            assert v.chunks is None
        assert v.compression is None
        assert v.compression_opts is None
        assert not v.fletcher32
        assert not v.shuffle
    ds.close()

    if is_h5py_char_working(tmp_netcdf, "z"):
        ds = h5netcdf.File(tmp_netcdf, "r", backend=backend)
        v = ds["z"]
        assert array_equal(v, _char_array)
        assert v.dtype == "S1"
        assert v.ndim == 2
        assert v.dimensions == ("z", "string3")
        assert list(v.attrs) == ["_FillValue"]
        assert v.attrs["_FillValue"] == b"X"
    else:
        ds = h5netcdf.File(tmp_netcdf, "r", **decode_vlen_strings, backend=backend)

    v = ds["scalar"]
    assert array_equal(v, np.array(2.0))
    assert v.dtype == "float32"
    assert v.ndim == 0
    assert v.dimensions == ()
    assert list(v.attrs) == []

    v = ds.variables["intscalar"]
    assert array_equal(v, np.array(2))
    assert v.dtype == intf
    assert v.ndim == 0
    assert v.dimensions == ()
    assert list(v.attrs) == []

    if ds.data_model == "NETCDF4":
        assert set(ds.groups) == {"subgroup"}
        v = ds["var_len_str"]
        if backend == "pyfive" or getattr(ds, "decode_vlen_strings", True):
            assert v[0] == _vlen_string
        else:
            assert v[0] == _vlen_string.encode("utf_8")
        v = ds["/subgroup/subvar"]
        assert v is ds["subgroup"]["subvar"]
        assert v is ds["subgroup/subvar"]
        assert v is ds["subgroup"]["/subgroup/subvar"]
        assert v.name == "/subgroup/subvar"
        assert ds["subgroup"].name == "/subgroup"
        assert ds["subgroup"].parent is ds
        assert array_equal(v, np.arange(4.0))
        assert v.dtype == "int32"
        assert v.ndim == 1
        assert v.dimensions == ("x",)
        assert list(v.attrs) == []

        assert ds["/subgroup/y_var"].shape == (10,)
        assert ds["/subgroup"].dimensions["y"].size == 10

        enum_dict = dict(one=1, two=2, three=3, missing=255)
        enum_type = ds.enumtypes["enum_t"]
        assert enum_type.enum_dict == enum_dict
        v = ds.variables["enum_var"]
        assert array_equal(v, np.ma.masked_equal([1, 2, 3, 255], 255))

    ds.close()


@pytest.mark.parametrize("unlimited_size", [0, 3], ids=["empty", "populated"])
def test_roundtrip_local(
    tmp_local_netcdf, wmod, rmod, bmod, decode_vlen, monkeypatch, unlimited_size
):
    # test matrix is created in conftest.py from available modules
    wmod = pytest.importorskip(wmod, reason=f"requires {wmod}")
    rmod = pytest.importorskip(rmod, reason=f"requires {rmod}")
    if bmod:
        _ = pytest.importorskip(bmod, reason=f"requires {bmod}")

    if wmod.__name__ in ["netCDF4", "h5netcdf.legacyapi"]:
        write_legacy_netcdf(tmp_local_netcdf, wmod, unlimited_size=unlimited_size)
    else:
        write_h5netcdf(tmp_local_netcdf, unlimited_size=unlimited_size)
    if bmod == "pyfive":
        monkeypatch.setenv("PYFIVE_UNSUPPORTED_FEATURE", "warn")
    if rmod.__name__ in ["netCDF4", "h5netcdf.legacyapi"]:
        read_legacy_netcdf(
            tmp_local_netcdf, rmod, wmod, backend=bmod, unlimited_size=unlimited_size
        )
    else:
        read_h5netcdf(
            tmp_local_netcdf,
            wmod,
            decode_vlen,
            backend=bmod,
            unlimited_size=unlimited_size,
        )


@requires_h5pyd
def test_roundtrip_h5pyd(tmp_remote_netcdf, decode_vlen_strings):
    write_h5netcdf(tmp_remote_netcdf)
    read_h5netcdf(tmp_remote_netcdf, h5netcdf, decode_vlen_strings, backend="h5pyd")


@requires_h5py
def test_write_compression_as_zlib(tmp_local_netcdf, netcdf_write_module):
    write_h5netcdf(tmp_local_netcdf, compression="zlib")
    read_legacy_netcdf(tmp_local_netcdf, netcdf_write_module, h5netcdf)


@pytest.mark.parametrize("strict", [True, False])
@pytest.mark.parametrize("dataset", [None, "enum_var"])
@pytest.mark.xfail(reason="STRPAD differences between netcdf4/h5netcdf")
def test_dump_netcdf4_vs_h5netcdf(
    tmp_local_netcdf,
    dataset,
    h5dump,
    data_model,
    strict,
):
    """Check that the generated file is identical to netCDF4 by comparing h5dump output."""
    import netCDF4

    import h5netcdf.legacyapi

    write_legacy_netcdf(tmp_local_netcdf, netCDF4, **data_model)
    expected = h5dump(tmp_local_netcdf, dataset=dataset, strict=strict)

    write_legacy_netcdf(tmp_local_netcdf, h5netcdf.legacyapi, **data_model)
    actual = h5dump(tmp_local_netcdf, dataset=dataset, strict=strict)

    assert actual == expected


@requires_h5py
def test_fileobj(decode_vlen_strings):
    fileobj = tempfile.TemporaryFile()
    write_h5netcdf(fileobj)
    read_h5netcdf(fileobj, h5netcdf, decode_vlen_strings, backend="h5py")
    fileobj = io.BytesIO()
    write_h5netcdf(fileobj)
    read_h5netcdf(fileobj, h5netcdf, decode_vlen_strings, backend="h5py")


@requires_h5py
@requires_pyfive
@pytest.mark.parametrize("reader", ["legacyapi", "h5netcdf"])
def test_fileobj_pyfive(monkeypatch, reader):
    fileobj = io.BytesIO()
    write_h5netcdf(fileobj)
    monkeypatch.setenv("PYFIVE_UNSUPPORTED_FEATURE", "warn")
    if reader == "legacyapi":
        read_legacy_netcdf(fileobj, legacyapi, h5netcdf, backend="pyfive")
    else:
        read_h5netcdf(fileobj, h5netcdf, {}, backend="pyfive")


@requires_h5py
def test_h5py_file_obj(tmp_local_netcdf, decode_vlen_strings):
    import h5py

    with h5py.File(tmp_local_netcdf, "w") as h5py_f:
        write_h5netcdf(h5py_f)
        read_h5netcdf(h5py_f, h5netcdf, decode_vlen_strings)

        # The h5py File object should still be open & usable, although the
        # h5netcdf file object has been closed.
        assert isinstance(h5py_f["foo"], h5py.Dataset)


def test_repr(tmp_local_or_remote_netcdf):
    write_h5netcdf(tmp_local_or_remote_netcdf)
    f = h5netcdf.File(tmp_local_or_remote_netcdf, "a")
    assert "h5netcdf.File" in repr(f)
    assert "subgroup" in repr(f)
    assert "foo" in repr(f)
    assert "other_attr" in repr(f)

    assert "h5netcdf.attrs.Attributes" in repr(f.attrs)
    assert "global" in repr(f.attrs)

    d = f.dimensions
    assert "h5netcdf.Dimensions" in repr(d)
    assert "x=<h5netcdf.Dimension 'x': size 4>" in repr(d)

    g = f["subgroup"]
    assert "h5netcdf.Group" in repr(g)
    assert "subvar" in repr(g)

    v = f["foo"]
    assert "h5netcdf.Variable" in repr(v)
    assert "float" in repr(v)
    assert "units" in repr(v)

    f.dimensions["temp"] = None
    assert "temp: <h5netcdf.Dimension 'temp': size 0 (unlimited)>" in repr(f)
    f.resize_dimension("temp", 5)
    assert "temp: <h5netcdf.Dimension 'temp': size 5 (unlimited)>" in repr(f)

    f.close()

    assert "Closed" in repr(f)
    assert "Closed" in repr(d)
    assert "Closed" in repr(g)
    assert "Closed" in repr(v)


def test_attrs_api(write_backend, read_backend, tmp_backend_netcdf):
    h5 = get_hdf5_module(tmp_backend_netcdf)
    with h5netcdf.File(tmp_backend_netcdf, "w", backend=write_backend) as ds:
        ds.attrs["conventions"] = "CF"
        ds.attrs["empty_string"] = h5.Empty(dtype=np.dtype("|S1"))
        ds.dimensions["x"] = 1
        v = ds.create_variable("x", ("x",), "i4")
        v.attrs.update({"units": "meters", "foo": "bar"})
    assert ds._closed
    with h5netcdf.File(tmp_backend_netcdf, "r", backend=read_backend) as ds:
        assert len(ds.attrs) == 2
        assert dict(ds.attrs) == {"conventions": "CF", "empty_string": b""}
        assert list(ds.attrs) == ["conventions", "empty_string"]
        assert dict(ds["x"].attrs) == {"units": "meters", "foo": "bar"}
        assert len(ds["x"].attrs) == 2
        assert sorted(ds["x"].attrs) == ["foo", "units"]


@requires_h5py
@pytest.mark.parametrize("reference_kind", ["object", "region"])
@pytest.mark.parametrize("null", [False, True])
@pytest.mark.parametrize(
    "shape, expected_shape",
    [
        ((), ()),
        ((0,), (0,)),
        ((1,), ()),
        ((2,), (2,)),
        ((1, 2), (2,)),
        ((2, 1), (2, 1)),
    ],
)
@pytest.mark.parametrize("location", ["/", "target"])
def test_reference_attributes(
    tmp_local_netcdf,
    local_backend,
    reference_kind,
    null,
    shape,
    expected_shape,
    location,
):
    # Regression test for reading HDF5 object and region reference attributes
    # checks the returned shape and that references retain their type and
    # resolve to the expected target.
    # https://github.com/h5netcdf/h5netcdf/issues/203
    import h5py

    if local_backend == "pyfive" and reference_kind == "region":
        pytest.skip("pyfive does not support region references")

    with h5py.File(tmp_local_netcdf, "w") as ds:
        target = ds.create_dataset("target", data=np.arange(6))
        if reference_kind == "object":
            reference = h5py.Reference() if null else target.ref
            dtype = h5py.ref_dtype
        else:
            reference = h5py.RegionReference() if null else target.regionref[1:4]
            dtype = h5py.regionref_dtype
        value = np.full(shape, reference, dtype=dtype) if shape else reference
        ds[location].attrs["reference"] = value

    backend = get_backend_module(local_backend)
    with (
        h5netcdf.File(tmp_local_netcdf, "r", backend=local_backend) as ds,
        backend.File(tmp_local_netcdf, "r") as raw,
    ):
        output = (ds if location == "/" else ds[location]).attrs["reference"]
        assert np.shape(output) == expected_shape
        if expected_shape:
            expected_type = np.ndarray if local_backend == "h5py" else list
            assert isinstance(output, expected_type)
        else:
            assert not isinstance(output, (np.ndarray, list))
        original = np.asarray(raw[location].attrs["reference"])
        for reference, expected in zip(np.asarray(output).flat, original.flat):
            assert type(reference) is type(expected)
            assert bool(reference) == bool(expected) == (not null)
            if not null:
                assert raw[reference].name == "/target"
                if reference_kind == "region":
                    np.testing.assert_array_equal(
                        raw[reference][reference], np.arange(1, 4)
                    )


@requires_h5py
def test_ragged_vlen_numeric_attributes(tmp_local_netcdf, local_backend):
    # Regression test for attrs.py: __getitem__ should only unwrap single-item
    # ndarrays/lists. A ragged vlen attribute with multiple arrays must remain a
    # collection, with each array's values preserved.
    # Related issue: https://github.com/h5netcdf/h5netcdf/issues/203
    import h5py

    values = [np.arange(2), np.arange(3)]
    data = np.empty(2, dtype=h5py.vlen_dtype(np.dtype("int64")))
    data[:] = values
    with h5py.File(tmp_local_netcdf, "w") as ds:
        ds.attrs["ragged"] = data

    with h5netcdf.File(tmp_local_netcdf, "r", backend=local_backend) as ds:
        output = ds.attrs["ragged"]
        assert len(output) == len(values)
        for actual, expected in zip(output, values):
            np.testing.assert_array_equal(actual, expected)


@requires_h5py
def test_hidden_reference_attributes(tmp_local_netcdf, local_backend):
    # Ensure HDF5 reference attributes used internally by h5netcdf remain hidden
    # from the public attrs API, including lookup, iteration, and dict conversion.
    # https://github.com/h5netcdf/h5netcdf/issues/203
    import h5py

    from h5netcdf.attrs import _HIDDEN_ATTRS

    with h5py.File(tmp_local_netcdf, "w") as ds:
        for name in _HIDDEN_ATTRS:
            ds.attrs[name] = ds.ref
        ds.attrs["visible"] = ds.ref

    with h5netcdf.File(tmp_local_netcdf, "r", backend=local_backend) as ds:
        assert list(ds.attrs) == ["visible"]
        assert len(ds.attrs) == 1
        assert list(dict(ds.attrs)) == ["visible"]
        for name in _HIDDEN_ATTRS:
            with raises(KeyError, match=name):
                ds.attrs[name]


def test_shape_is_tied_to_coordinate(tmp_local_or_remote_netcdf):
    with h5netcdf.legacyapi.Dataset(
        tmp_local_or_remote_netcdf,
        "w",
    ) as ds:
        ds.createDimension("x", size=None)
        ds.createVariable("xvar", int, ("x",))
        ds["xvar"][:5] = np.arange(5)
        assert ds["xvar"].shape == (5,)
        ds.createVariable("yvar", int, ("x",))
        ds["yvar"][:10] = np.arange(10)
        assert ds["yvar"].shape == (10,)
        # The shape of the xvar should change too
        # this is in order to be in line with the behavior
        # of netCDF4-c
        assert ds["xvar"].shape == (10,)


def test_optional_netcdf4_attrs(write_backend, read_backend, tmp_backend_netcdf):
    h5 = get_hdf5_module(tmp_backend_netcdf)
    with h5.File(tmp_backend_netcdf, "w") as f:
        foo_data = np.arange(50).reshape(5, 10)
        f.create_dataset("foo", data=foo_data)
        f.create_dataset("x", data=np.arange(5))
        f.create_dataset("y", data=np.arange(10))
        f["x"].make_scale()
        f["y"].make_scale()
        f["foo"].dims[0].attach_scale(f["x"])
        f["foo"].dims[1].attach_scale(f["y"])
    with h5netcdf.File(tmp_backend_netcdf, "r", backend=read_backend) as ds:
        assert ds["foo"].dimensions == ("x", "y")
        assert ds.dimensions.keys() == {"x", "y"}
        assert ds.dimensions["x"].size == 5
        assert ds.dimensions["y"].size == 10
        assert array_equal(ds["foo"], foo_data)


def test_error_handling(tmp_local_or_remote_netcdf):
    with h5netcdf.File(tmp_local_or_remote_netcdf, "w") as ds:
        ds.dimensions["x"] = 1
        with raises(ValueError, match="already exists"):
            ds.dimensions["x"] = 2
        with raises(ValueError, match="cannot modify existing dimension"):
            ds.dimensions = {"x": 2}
        with raises(
            ValueError, match="new dimensions do not include existing dimension"
        ):
            ds.dimensions = {"y": 3}
        ds.create_variable("x", ("x",), dtype=float)
        with raises(ValueError, match="unable to create variable"):
            ds.create_variable("x", ("x",), dtype=float)
        with raises(ValueError, match="name parameter cannot be an empty string"):
            ds.create_variable("y/", ("x",), dtype=float)
        ds.create_group("subgroup")
        with raises(ValueError, match="unable to create group"):
            ds.create_group("subgroup")


def test_decode_string_error(tmp_local_or_remote_netcdf):
    write_h5netcdf(tmp_local_or_remote_netcdf)
    with raises(TypeError, match="keyword argument is not allowed"):
        with h5netcdf.legacyapi.Dataset(
            tmp_local_or_remote_netcdf, "r", decode_vlen_strings=True
        ) as ds:
            assert ds.name == "/"


def create_invalid_netcdf_data():
    foo_data = np.arange(125).reshape(5, 5, 5)
    bar_data = np.arange(625).reshape(25, 5, 5)
    var = {"foo1": foo_data, "foo2": bar_data, "foo3": foo_data, "foo4": bar_data}
    var2 = {"x": 5, "y": 5, "z": 5, "x1": 25, "y1": 5, "z1": 5}
    return var, var2


def check_invalid_netcdf4(var, i):
    pdim = "phony_dim_{}"
    assert var["foo1"].dimensions[0] == pdim.format(i * 4)
    assert var["foo1"].dimensions[1] == pdim.format(1 + i * 4)
    assert var["foo1"].dimensions[2] == pdim.format(2 + i * 4)
    assert var["foo2"].dimensions[0] == pdim.format(3 + i * 4)
    assert var["foo2"].dimensions[1] == pdim.format(0 + i * 4)
    assert var["foo2"].dimensions[2] == pdim.format(1 + i * 4)
    assert var["foo3"].dimensions[0] == pdim.format(i * 4)
    assert var["foo3"].dimensions[1] == pdim.format(1 + i * 4)
    assert var["foo3"].dimensions[2] == pdim.format(2 + i * 4)
    assert var["foo4"].dimensions[0] == pdim.format(3 + i * 4)
    assert var["foo4"].dimensions[1] == pdim.format(i * 4)
    assert var["foo4"].dimensions[2] == pdim.format(1 + i * 4)
    assert var["x"].dimensions[0] == pdim.format(i * 4)
    assert var["y"].dimensions[0] == pdim.format(i * 4)
    assert var["z"].dimensions[0] == pdim.format(i * 4)
    assert var["x1"].dimensions[0] == pdim.format(3 + i * 4)
    assert var["y1"].dimensions[0] == pdim.format(i * 4)
    assert var["z1"].dimensions[0] == pdim.format(i * 4)


def test_invalid_netcdf4(write_backend, read_backend, tmp_backend_netcdf):
    h5 = get_hdf5_module(tmp_backend_netcdf)
    with h5.File(tmp_backend_netcdf, "w") as f:
        var, var2 = create_invalid_netcdf_data()
        grps = ["bar", "baz"]
        for grp in grps:
            fx = f.create_group(grp)
            for k, v in var.items():
                fx.create_dataset(k, data=v)
            for k, v in var2.items():
                fx.create_dataset(k, data=np.arange(v))

    with h5netcdf.File(
        tmp_backend_netcdf, "r", phony_dims="sort", backend=read_backend
    ) as dsr:
        for i, grp in enumerate(grps):
            var = dsr[grp].variables
            check_invalid_netcdf4(var, i)

    with h5netcdf.File(
        tmp_backend_netcdf, "r", phony_dims="access", backend=read_backend
    ) as dsr:
        for i, grp in enumerate(grps):
            var = dsr[grp].variables
            check_invalid_netcdf4(var, i)

    if not tmp_backend_netcdf.startswith(remote_h5) and has_netCDF4:
        import netCDF4

        # netcdf4 package does not work with remote HDF5 files
        with netCDF4.Dataset(tmp_backend_netcdf, "r") as dsr:
            for i, grp in enumerate(grps):
                var = dsr[grp].variables
                check_invalid_netcdf4(var, i)

    with h5netcdf.File(tmp_backend_netcdf, "r", backend=read_backend) as ds:
        with raises(ValueError, match="has no dimension scale associated"):
            ds["bar"].variables["foo1"].dimensions

    with raises(ValueError, match="unknown value"):
        with h5netcdf.File(
            tmp_backend_netcdf, "r", phony_dims="srt", backend=read_backend
        ) as ds:
            pass


def test_fake_phony_dims(tmp_local_or_remote_netcdf):
    # tests writing of dimension with phony naming scheme
    # see https://github.com/h5netcdf/h5netcdf/issues/178
    with h5netcdf.File(tmp_local_or_remote_netcdf, mode="w") as ds:
        ds.dimensions["phony_dim_0"] = 3


def check_invalid_netcdf4_mixed(var, i):
    pdim = f"phony_dim_{i}"
    assert var["foo1"].dimensions[0] == "y1"
    assert var["foo1"].dimensions[1] == "z1"
    assert var["foo1"].dimensions[2] == pdim
    assert var["foo2"].dimensions[0] == "x1"
    assert var["foo2"].dimensions[1] == "y1"
    assert var["foo2"].dimensions[2] == "z1"
    assert var["foo3"].dimensions[0] == "y1"
    assert var["foo3"].dimensions[1] == "z1"
    assert var["foo3"].dimensions[2] == pdim
    assert var["foo4"].dimensions[0] == "x1"
    assert var["foo4"].dimensions[1] == "y1"
    assert var["foo4"].dimensions[2] == "z1"
    assert var["x"].dimensions[0] == "y1"
    assert var["y"].dimensions[0] == "y1"
    assert var["z"].dimensions[0] == "y1"
    assert var["x1"].dimensions[0] == "x1"
    assert var["y1"].dimensions[0] == "y1"
    assert var["z1"].dimensions[0] == "z1"


def test_invalid_netcdf4_mixed(write_backend, read_backend, tmp_backend_netcdf):
    h5 = get_hdf5_module(tmp_backend_netcdf)
    with h5.File(tmp_backend_netcdf, "w") as f:
        var, var2 = create_invalid_netcdf_data()
        for k, v in var.items():
            f.create_dataset(k, data=v)
        for k, v in var2.items():
            f.create_dataset(k, data=np.arange(v))

        f["x1"].make_scale()
        f["y1"].make_scale()
        f["z1"].make_scale()
        f["foo2"].dims[0].attach_scale(f["x1"])
        f["foo2"].dims[1].attach_scale(f["y1"])
        f["foo2"].dims[2].attach_scale(f["z1"])

    with h5netcdf.File(
        tmp_backend_netcdf, "r", phony_dims="sort", backend=read_backend
    ) as ds:
        var = ds.variables
        check_invalid_netcdf4_mixed(var, 3)

    with h5netcdf.File(
        tmp_backend_netcdf, "r", phony_dims="access", backend=read_backend
    ) as ds:
        var = ds.variables
        check_invalid_netcdf4_mixed(var, 0)

    if not tmp_backend_netcdf.startswith(remote_h5) and has_netCDF4:
        import netCDF4

        # netcdf4 package does not work with remote HDF5 files
        with netCDF4.Dataset(tmp_backend_netcdf, "r") as ds:
            var = ds.variables
            check_invalid_netcdf4_mixed(var, 3)

    with h5netcdf.File(tmp_backend_netcdf, "r", backend=read_backend) as ds:
        with raises(ValueError, match="has no dimension scale associated with"):
            ds.variables["foo1"].dimensions


def test_invalid_netcdf_malformed_dimension_scales(
    write_backend, read_backend, tmp_backend_netcdf
):
    h5 = get_hdf5_module(tmp_backend_netcdf)
    with h5.File(tmp_backend_netcdf, "w") as f:
        foo_data = np.arange(125).reshape(5, 5, 5)
        f.create_dataset("foo1", data=foo_data)
        f.create_dataset("x", data=np.arange(5))
        f.create_dataset("y", data=np.arange(5))
        f.create_dataset("z", data=np.arange(5))

        f["x"].make_scale()
        f["y"].make_scale()
        f["z"].make_scale()
        f["foo1"].dims[0].attach_scale(f["x"])

    with raises(ValueError, match="has mixing of labeled and unlabeled dimensions"):
        with h5netcdf.File(tmp_backend_netcdf, "r", backend=read_backend) as ds:
            assert ds
            print(ds)

    with raises(ValueError, match="has mixing of labeled and unlabeled dimensions"):
        with h5netcdf.File(
            tmp_backend_netcdf, "r", phony_dims="sort", backend=read_backend
        ) as ds:
            assert ds
            print(ds)


def test_hierarchical_access_auto_create(
    write_backend, read_backend, tmp_backend_netcdf
):
    ds = h5netcdf.File(tmp_backend_netcdf, "w", backend=write_backend)
    ds.create_variable("/foo/bar", data=1)
    g = ds.create_group("foo/baz")
    g.create_variable("/foo/hello", data=2)
    assert set(ds) == {"foo"}
    assert set(ds["foo"]) == {"bar", "baz", "hello"}
    ds.close()

    ds = h5netcdf.File(tmp_backend_netcdf, "r", backend=read_backend)
    assert set(ds) == {"foo"}
    assert set(ds["foo"]) == {"bar", "baz", "hello"}
    ds.close()


def test_Netcdf4Dimid(write_backend, read_backend, tmp_backend_netcdf):
    # regression test for https://github.com/h5netcdf/h5netcdf/issues/53
    with h5netcdf.File(tmp_backend_netcdf, "w", backend=write_backend) as f:
        f.dimensions["x"] = 1
        g = f.create_group("foo")
        g.dimensions["x"] = 2
        g.dimensions["y"] = 3

    h5 = get_backend_module(read_backend)
    with h5.File(tmp_backend_netcdf, "r") as f:
        # all dimension IDs should be present exactly once
        dim_ids = {f[name].attrs["_Netcdf4Dimid"] for name in ["x", "foo/x", "foo/y"]}
        assert dim_ids == {0, 1, 2}


@requires_h5py
@requires_netCDF4
def test_netcdf4_dimid_only_on_dimension_scales(tmp_local_netcdf):
    import h5py
    import netCDF4

    with h5netcdf.File(tmp_local_netcdf, "w") as f:
        f.dimensions["x"] = 3
        f.dimensions["time"] = None

        ordinary = f.create_variable("ordinary", ("x",), dtype="i4")
        unlimited = f.create_variable("unlimited", ("time",), dtype="i4")

        ordinary[:] = [1, 2, 3]
        f.resize_dimension("time", 1)
        unlimited[:] = [4]

    with h5py.File(tmp_local_netcdf, "r") as f:
        assert "_Netcdf4Dimid" in f["x"].attrs
        assert "_Netcdf4Dimid" in f["time"].attrs
        assert "_Netcdf4Dimid" not in f["ordinary"].attrs
        assert "_Netcdf4Dimid" not in f["unlimited"].attrs

    with netCDF4.Dataset(tmp_local_netcdf) as f:
        assert len(f.dimensions["x"]) == 3
        assert f.dimensions["time"].isunlimited()
        np.testing.assert_array_equal(f.variables["ordinary"][:], [1, 2, 3])
        np.testing.assert_array_equal(f.variables["unlimited"][:], [4])


@requires_netCDF4
def test_reading_str_array_from_netCDF4(
    tmp_local_netcdf, local_backend, decode_vlen_strings
):
    # This tests reading string variables created by netCDF4
    import netCDF4

    with netCDF4.Dataset(tmp_local_netcdf, "w") as ds:
        ds.createDimension("foo1", _string_array.shape[0])
        ds.createDimension("foo2", _string_array.shape[1])
        ds.createVariable("bar", str, ("foo1", "foo2"))
        ds.variables["bar"][:] = _string_array

    ds = h5netcdf.File(
        tmp_local_netcdf, "r", backend=local_backend, **decode_vlen_strings
    )

    v = ds.variables["bar"]
    # pyfive always encodes strings
    if local_backend == "pyfive" or getattr(ds, "decode_vlen_strings", True):
        assert array_equal(v, _string_array)
    else:
        assert array_equal(v, np.char.encode(_string_array))

    ds.close()


def test_nc_properties_new(write_backend, read_backend, tmp_backend_netcdf):
    with h5netcdf.File(tmp_backend_netcdf, "w", backend=write_backend) as _:
        pass
    h5 = get_backend_module(read_backend)
    with h5.File(tmp_backend_netcdf, "r") as f:
        assert b"h5netcdf" in f.attrs["_NCProperties"]


def test_failed_read_open_and_clean_delete(tmpdir, local_backend):
    # A file that does not exist but is opened for
    # reading should only raise an IOError and
    # no AttributeError at garbage collection.
    path = str(tmpdir.join("this_file_does_not_exist.nc"))
    try:
        with h5netcdf.File(path, "r", backend=local_backend) as ds:
            assert ds
    except OSError:
        pass

    # Look at garbage collection:
    # A simple gc.collect() does not raise an exception.
    # Must seek the File object and imitate its del command
    # by forcing it to close.
    obj_list = gc.get_objects()
    for obj in obj_list:
        try:
            is_h5netcdf_File = isinstance(obj, h5netcdf.File)
        except AttributeError:
            is_h5netcdf_File = False
        if is_h5netcdf_File:
            obj.close()


def test_create_variable_matching_saved_dimension(
    write_backend, read_backend, tmp_backend_netcdf
):
    if write_backend == "h5pyd":
        # revisit after https://github.com/HDFGroup/h5pyd/issues/306 is fixed
        pytest.skip("Known failure with h5pyd")
    h5 = get_backend_module(read_backend)
    with h5netcdf.File(tmp_backend_netcdf, "w", backend=write_backend) as f:
        f.dimensions["x"] = 2
        f.create_variable("y", data=[1, 2], dimensions=("x",))

    with h5.File(tmp_backend_netcdf, "r") as f:
        dim = (
            list(f["y"].dims[0])
            if read_backend == "pyfive"
            else f["y"].dims[0].values()
        )
        dimlen = f"{dim[0].size:10}"
        name = (
            f["y"].dims[0][0].attrs["NAME"].decode()
            if read_backend == "pyfive"
            else f["y"].dims[0].keys()[0]
        )
        assert name == NOT_A_VARIABLE.decode("ascii") + dimlen

    with h5netcdf.File(tmp_backend_netcdf, "a", backend=write_backend) as f:
        f.create_variable("x", data=[0, 1], dimensions=("x",))

    with h5.File(tmp_backend_netcdf, "r") as f:
        name = (
            f["y"].dims[0][0].attrs["NAME"].decode()
            if read_backend == "pyfive"
            else f["y"].dims[0].keys()[0]
        )
        assert name == "x"


def test_invalid_netcdf_error(tmp_local_or_remote_netcdf):
    if tmp_local_or_remote_netcdf.startswith(remote_h5):
        pytest.skip("Remote HDF5 does not yet support LZF compression")
    with h5netcdf.File(tmp_local_or_remote_netcdf, "w", invalid_netcdf=False) as f:
        # valid
        f.create_variable(
            "lzf_compressed", data=[1], dimensions=("x"), compression="lzf"
        )
        with raises(
            h5netcdf.CompatibilityError,
            match="scale-offset filters are not a supported NetCDF feature",
        ):
            f.create_variable("scaleoffset", data=[1], dimensions=("x",), scaleoffset=0)


def test_invalid_netcdf_okay(write_backend, read_backend, tmp_backend_netcdf):
    if tmp_backend_netcdf.startswith(remote_h5):
        pytest.skip("h5pyd does not support NumPy complex dtype yet")
    with warns(UserWarning, match="invalid netcdf features"):
        with h5netcdf.File(
            tmp_backend_netcdf, "w", invalid_netcdf=True, backend=write_backend
        ) as f:
            f.create_variable(
                "lzf_compressed", data=[1], dimensions=("x"), compression="lzf"
            )
            f.create_variable("complex", data=1j)
            f.attrs["complex_attr"] = 1j
            f.create_variable("scaleoffset", data=[1], dimensions=("x",), scaleoffset=0)
    kwargs = {}
    if read_backend == "pyfive":
        kwargs["unsupported_hdf5_features"] = "warn"

    with h5netcdf.File(tmp_backend_netcdf, "r", backend=read_backend, **kwargs) as f:
        np.testing.assert_equal(f["lzf_compressed"][:], [1])
        assert f["complex"][...] == 1j
        assert f.attrs["complex_attr"] == 1j
        if read_backend == "pyfive":
            expected_errors = pytest.raises(
                NotImplementedError, match="Filter with id: 6 import not supported"
            )
        else:
            expected_errors = memoryview(b"")
        with expected_errors:
            np.testing.assert_equal(f["scaleoffset"][:], [1])
    h5 = get_hdf5_module(read_backend)
    with h5.File(tmp_backend_netcdf, "r") as f:
        assert "_NCProperties" not in f.attrs


@requires_netCDF4
def test_invalid_netcdf_overwrite_valid(tmp_local_netcdf, local_backend):
    import netCDF4

    if local_backend == "pyfive":
        # we need to skip this test, I've traced that down to using
        # Layout: Compound Properties Description for Datatype Version 3
        # meaning OPAQUE types, currently pyfive only extracts Version 1
        pytest.skip(
            "Layout: Compound Properties Description for Datatype Version 3\n"
            "meaning OPAQUE types, currently pyfive only extracts Version 1\n"
            "struct.error: unpack_from requires a buffer of at least 60 bytes\n"
            "for unpacking 8 bytes at offset 52 (actual buffer size is 58)"
        )
    # https://github.com/h5netcdf/h5netcdf/issues/165
    with netCDF4.Dataset(tmp_local_netcdf, mode="w"):
        pass
    with warns(UserWarning, match="You are writing invalid netcdf features"):
        with h5netcdf.File(tmp_local_netcdf, "a", invalid_netcdf=True) as f:
            f.create_variable(
                "lzf_compressed", data=[1], dimensions=("x"), compression="lzf"
            )
            f.create_variable("complex", data=1j)
            f.attrs["complex_attr"] = 1j
            f.create_variable("scaleoffset", data=[1], dimensions=("x",), scaleoffset=0)

    kwargs = {}
    if local_backend == "pyfive":
        kwargs["unsupported_hdf5_features"] = "warn"

    with h5netcdf.File(tmp_local_netcdf, "r", backend=local_backend, **kwargs) as f:
        np.testing.assert_equal(f["lzf_compressed"][:], [1])
        assert f["complex"][...] == 1j
        assert f.attrs["complex_attr"] == 1j
        if local_backend == "pyfive":
            expected_errors = pytest.raises(
                NotImplementedError, match="Filter with id: 6 import supported"
            )
        else:
            expected_errors = memoryview(b"")
        with expected_errors:
            np.testing.assert_equal(f["scaleoffset"][:], [1])
    h5 = get_backend_module(local_backend)
    with h5.File(tmp_local_netcdf, "r") as f:
        assert "_NCProperties" not in f.attrs


def test_reopen_file_different_dimension_sizes(tmp_local_netcdf):
    # regression test for https://github.com/h5netcdf/h5netcdf/issues/55
    with h5netcdf.File(tmp_local_netcdf, "w") as f:
        f.create_variable("/one/foo", data=[1], dimensions=("x",))
    with h5netcdf.File(tmp_local_netcdf, "a") as f:
        f.create_variable("/two/foo", data=[1, 2], dimensions=("x",))
    if has_netCDF4:
        import netCDF4

        with netCDF4.Dataset(tmp_local_netcdf, "r") as f:
            assert f.groups["one"].variables["foo"][...].shape == (1,)


def test_invalid_then_valid_no_ncproperties(
    write_backend, read_backend, tmp_backend_netcdf
):
    with warns(UserWarning, match="invalid netcdf features"):
        with h5netcdf.File(
            tmp_backend_netcdf, "w", backend=write_backend, invalid_netcdf=True
        ):
            pass
    with h5netcdf.File(tmp_backend_netcdf, "a", backend=write_backend):
        pass
    h5 = get_backend_module(read_backend)
    with h5.File(tmp_backend_netcdf, "r") as f:
        # still not a valid netcdf file
        assert "_NCProperties" not in f.attrs


def test_creating_and_resizing_unlimited_dimensions(
    write_backend, read_backend, tmp_backend_netcdf
):
    with h5netcdf.File(tmp_backend_netcdf, "w", backend=write_backend) as f:
        f.dimensions["x"] = None
        f.dimensions["y"] = 15
        f.dimensions["z"] = None
        f.resize_dimension("z", 20)

        with raises(ValueError, match="is not unlimited and thus cannot be resized"):
            f.resize_dimension("y", 20)

    h5 = get_backend_module(read_backend)
    # Assert some behavior observed by using the C netCDF bindings.
    with h5.File(tmp_backend_netcdf, "r") as f:
        assert f["x"].shape == (0,)
        assert f["x"].maxshape == (None,)
        assert f["y"].shape == (15,)
        assert f["y"].maxshape == (15,)
        assert f["z"].shape == (20,)
        assert f["z"].maxshape == (None,)


def test_creating_variables_with_unlimited_dimensions(
    write_backend, read_backend, tmp_backend_netcdf
):
    with h5netcdf.File(tmp_backend_netcdf, "w", backend=write_backend) as f:
        f.dimensions["x"] = None
        f.dimensions["y"] = 2

        # Creating a variable without data will initialize an array with zero
        # length.
        f.create_variable("dummy", dimensions=("x", "y"), dtype=np.int64)
        assert f.variables["dummy"].shape == (0, 2)
        assert f.variables["dummy"]._h5ds.maxshape == (None, 2)

        # Trying to create a variable while the current size of the dimension
        # is still zero will fail.
        with raises(ValueError, match="Shape tuple is incompatible with data"):
            f.create_variable(
                "dummy2", data=np.array([[1, 2], [3, 4]]), dimensions=("x", "y")
            )

        # Creating a coordinate variable
        f.create_variable("x", dimensions=("x",), dtype=np.int64)

        # Resize data.
        assert f.variables["dummy"].shape == (0, 2)
        f.resize_dimension("x", 3)
        # This will also force a resize of the existing variables and it will
        # be padded with zeros.
        assert f.dimensions["x"].size == 3
        np.testing.assert_allclose(f.variables["dummy"], np.zeros((3, 2)))

        # Creating another variable with no data will now also take the shape
        # of the current dimensions.
        f.create_variable("dummy3", dimensions=("x", "y"), dtype=np.int64)
        assert f.variables["dummy3"].shape == (3, 2)
        assert f.variables["dummy3"]._h5ds.maxshape == (None, 2)
        np.testing.assert_allclose(f.variables["dummy3"], np.zeros((3, 2)))

        # Writing to a variable with an unlimited dimension raises
        if tmp_backend_netcdf.startswith(remote_h5):
            expected_errors = raises(ValueError, match="cannot reshape")
        else:
            expected_errors = raises(TypeError, match="Can't broadcast")
        with expected_errors as e:
            f.variables["dummy3"][:] = np.ones((5, 2))
        if tmp_backend_netcdf.startswith(remote_h5):
            assert e.value.args[0] == "cannot reshape array of size 10 into shape (3,2)"
        else:
            assert e.value.args[0] == "Can't broadcast (5, 2) -> (3, 2)"
        assert f.variables["dummy3"].shape == (3, 2)
        assert f.variables["dummy3"]._h5ds.maxshape == (None, 2)
        assert f["x"].shape == (3,)
        assert f.dimensions["x"].size == 3
        # original data is kept
        np.testing.assert_allclose(f.variables["dummy3"], np.zeros((3, 2)))

    # Close and read again to also test correct parsing of unlimited
    # dimensions.
    with h5netcdf.File(tmp_backend_netcdf, "r", backend=read_backend) as f:
        assert f.dimensions["x"].isunlimited()
        assert f.dimensions["x"].size == 3
        assert f._h5file["x"].maxshape == (None,)
        assert f._h5file["x"].shape == (3,)

        assert f.dimensions["y"].size == 2
        assert f._h5file["y"].maxshape == (2,)
        assert f._h5file["y"].shape == (2,)


def test_writing_to_an_unlimited_dimension(tmp_local_or_remote_netcdf):
    with h5netcdf.File(tmp_local_or_remote_netcdf, "w") as f:
        # Two dimensions, only one is unlimited.
        f.dimensions["x"] = None
        f.dimensions["y"] = 3
        f.dimensions["z"] = None

        # Cannot create it without first resizing it.
        with raises(ValueError, match="Shape tuple is incompatible with data"):
            f.create_variable(
                "dummy1", data=np.array([[1, 2, 3]]), dimensions=("x", "y")
            )

        # Without data.
        f.create_variable("dummy1", dimensions=("x", "y"), dtype=np.int64)
        f.create_variable("dummy2", dimensions=("x", "y"), dtype=np.int64)
        f.create_variable("dummy3", dimensions=("x", "y"), dtype=np.int64)
        f.create_variable("dummyX", dimensions=("x", "y", "z"), dtype=np.int64)
        g = f.create_group("test")
        g.create_variable("dummy4", dimensions=("y", "x", "x"), dtype=np.int64)
        g.create_variable("dummy5", dimensions=("y", "y"), dtype=np.int64)

        assert f.variables["dummy1"].shape == (0, 3)
        assert f.variables["dummy2"].shape == (0, 3)
        assert f.variables["dummy3"].shape == (0, 3)
        assert f.variables["dummyX"].shape == (0, 3, 0)
        assert g.variables["dummy4"].shape == (3, 0, 0)
        assert g.variables["dummy5"].shape == (3, 3)

        # resize dimensions and all connected variables
        f.resize_dimension("x", 2)
        assert f.variables["dummy1"].shape == (2, 3)
        assert f.variables["dummy2"].shape == (2, 3)
        assert f.variables["dummy3"].shape == (2, 3)
        assert f.variables["dummyX"].shape == (2, 3, 0)
        assert g.variables["dummy4"].shape == (3, 2, 2)
        assert g.variables["dummy5"].shape == (3, 3)

        # broadcast writing
        if tmp_local_or_remote_netcdf.startswith(remote_h5):
            expected_errors = raises(ValueError, match="cannot reshape")
        else:
            # We don't expect any errors. This is effectively a void context manager
            expected_errors = memoryview(b"")
        with expected_errors as e:
            f.variables["dummy3"][...] = [[1, 2, 3]]
            np.testing.assert_allclose(f.variables["dummy3"], [[1, 2, 3], [1, 2, 3]])
        if tmp_local_or_remote_netcdf.startswith(remote_h5):
            assert "cannot reshape array of size 3 into shape (2,3)" in e.value.args[0]


@requires_h5py
@requires_netCDF4
def test_c_api_can_read_unlimited_dimensions(tmp_local_netcdf):
    import netCDF4

    with h5netcdf.File(tmp_local_netcdf, "w") as f:
        # Three dimensions, only one is limited.
        f.dimensions["x"] = None
        f.dimensions["y"] = 3
        f.dimensions["z"] = None
        f.create_variable("dummy1", dimensions=("x", "y"), dtype=np.int64)
        f.create_variable("dummy2", dimensions=("y", "x", "x"), dtype=np.int64)
        g = f.create_group("test")
        g.create_variable("dummy3", dimensions=("y", "y"), dtype=np.int64)
        g.create_variable("dummy4", dimensions=("z", "z"), dtype=np.int64)
        f.resize_dimension("x", 2)

    with netCDF4.Dataset(tmp_local_netcdf, "r") as f:
        assert f.dimensions["x"].size == 2
        assert f.dimensions["x"].isunlimited() is True
        assert f.dimensions["y"].size == 3
        assert f.dimensions["y"].isunlimited() is False
        assert f.dimensions["z"].size == 0
        assert f.dimensions["z"].isunlimited() is True

        assert f.variables["dummy1"].shape == (2, 3)
        assert f.variables["dummy2"].shape == (3, 2, 2)
        g = f.groups["test"]
        assert g.variables["dummy3"].shape == (3, 3)
        assert g.variables["dummy4"].shape == (0, 0)


@requires_h5py
@requires_netCDF4
def test_reading_unlimited_dimensions_created_with_c_api(
    tmp_local_netcdf, local_backend
):
    import netCDF4

    with netCDF4.Dataset(tmp_local_netcdf, "w") as f:
        f.createDimension("x", None)
        f.createDimension("y", 3)
        f.createDimension("z", None)

        dummy1 = f.createVariable("dummy1", float, ("x", "y"))
        f.createVariable("dummy2", float, ("y", "x", "x"))
        g = f.createGroup("test")
        g.createVariable("dummy3", float, ("y", "y"))
        g.createVariable("dummy4", float, ("z", "z"))

        # Assign something to trigger a resize.
        dummy1[:] = [[1, 2, 3], [4, 5, 6]]

        # Create another variable with same dimensions
        f.createVariable("dummy5", float, ("x", "y"))

    with h5netcdf.File(tmp_local_netcdf, "r", backend=local_backend) as f:
        print(list(f._root.dims))
        assert f.dimensions["x"].isunlimited()
        assert f.dimensions["y"].size == 3
        assert f.dimensions["z"].isunlimited()

        # This is parsed correctly due to h5netcdf's init trickery.
        assert f.dimensions["x"].size == 2
        assert f.dimensions["y"].size == 3
        assert f.dimensions["z"].size == 0

        # But the actual data-set and arrays are not correct.
        # assert f["dummy1"].shape == (2, 3)
        # XXX: This array has some data with dimension x - netcdf does not
        # appear to keep dimensions consistent.
        # With https://github.com/h5netcdf/h5netcdf/pull/103 h5netcdf will
        # return a padded array
        assert f["dummy2"].shape == (3, 2, 2)
        assert f["dummy5"].shape == (2, 3)

        assert f.groups["test"]["dummy3"].shape == (3, 3)
        assert f.groups["test"]["dummy4"].shape == (0, 0)

        # regression test for https://github.com/pydata/xarray/issues/10818
        # h5netcdf issue https://github.com/h5netcdf/h5netcdf/issues/287
        # slicing a variable with slice exceeding it's shape
        # should return only up to shape-size
        assert f["dummy1"][:10, :2].shape == (2, 2)


def test_reading_unused_unlimited_dimension(tmp_local_or_remote_netcdf):
    """Test reading a file with unused dimension of unlimited size"""
    with h5netcdf.File(tmp_local_or_remote_netcdf, "w") as f:
        f.dimensions = {"x": None}
        f.resize_dimension("x", 5)
        assert f.dimensions["x"].isunlimited()
        assert f.dimensions["x"].size == 5


@requires_h5py
@requires_netCDF4
def test_reading_special_datatype_created_with_c_api(tmp_local_netcdf, local_backend):
    """Test reading a file with unsupported Datatype"""
    import netCDF4

    with netCDF4.Dataset(tmp_local_netcdf, "w") as f:
        complex128 = np.dtype([("real", np.float64), ("imag", np.float64)])
        f.createCompoundType(complex128, "complex128")
    kwargs = {}
    if local_backend == "pyfive":
        kwargs["unsupported_hdf5_features"] = "warn"

    with h5netcdf.File(tmp_local_netcdf, "r", backend=local_backend, **kwargs) as f:
        pass


@requires_h5py_ge_3_7_0
def test_nc4_non_coord(tmp_local_or_remote_netcdf):
    # Here we generate a few variables and coordinates
    # The default should be to track the order of creation
    # Thus, on reopening the file, the order in which
    # the variables are listed should be maintained
    # y   --   refers to the coordinate y
    # _nc4_non_coord_y  --  refers to the data y
    with h5netcdf.File(tmp_local_or_remote_netcdf, "w") as f:
        f.dimensions = {"x": None, "y": 2}
        f.create_variable("test", dimensions=("x",), dtype=np.int64)
        f.create_variable("y", dimensions=("x",), dtype=np.int64)

    with h5netcdf.File(tmp_local_or_remote_netcdf, "r") as f:
        assert list(f.dimensions) == ["x", "y"]
        assert f.dimensions["x"].size == 0
        assert f.dimensions["x"].isunlimited()
        assert f.dimensions["y"].size == 2
        assert list(f.variables) == ["test", "y"]
        assert list(f._h5group.keys()) == ["x", "y", "test", "_nc4_non_coord_y"]

    with h5netcdf.File(tmp_local_or_remote_netcdf, "w") as f:
        f.dimensions = {"x": None, "y": 2}
        f.create_variable("y", dimensions=("x",), dtype=np.int64)
        f.create_variable("test", dimensions=("x",), dtype=np.int64)

    with h5netcdf.File(tmp_local_or_remote_netcdf, "r") as f:
        assert list(f.dimensions) == ["x", "y"]
        assert f.dimensions["x"].size == 0
        assert f.dimensions["x"].isunlimited()
        assert f.dimensions["y"].size == 2
        assert list(f.variables) == ["y", "test"]
        assert list(f._h5group.keys()) == ["x", "y", "_nc4_non_coord_y", "test"]


@requires_netCDF4
def test_overwrite_existing_file(tmp_local_netcdf):
    import netCDF4

    # create file with _NCProperties attribute
    with netCDF4.Dataset(tmp_local_netcdf, "w") as ds:
        ds.createDimension("x", 10)

    # check attribute
    with h5netcdf.File(tmp_local_netcdf, "r") as ds:
        assert ds.attrs._h5attrs.get("_NCProperties", False)

    # overwrite file with legacyapi
    with legacyapi.Dataset(tmp_local_netcdf, "w") as ds:
        ds.createDimension("x", 10)

    # check attribute
    with h5netcdf.File(tmp_local_netcdf, "r") as ds:
        assert ds.attrs._h5attrs.get("_NCProperties", False)

    # overwrite file with new api
    with h5netcdf.File(tmp_local_netcdf, "w") as ds:
        ds.dimensions["x"] = 10

    # check attribute
    with h5netcdf.File(tmp_local_netcdf, "r") as ds:
        assert ds.attrs._h5attrs.get("_NCProperties", False)


def test_overwrite_existing_remote_file(tmp_local_or_remote_netcdf):
    # create file with legacyapi
    with legacyapi.Dataset(tmp_local_or_remote_netcdf, "w") as ds:
        ds.createDimension("x", 10)

    # check attribute
    with h5netcdf.File(tmp_local_or_remote_netcdf, "r") as ds:
        assert ds.attrs._h5attrs.get("_NCProperties", False)

    # overwrite file with new api
    with h5netcdf.File(tmp_local_or_remote_netcdf, "w") as ds:
        ds.dimensions["x"] = 10

    # check attribute
    with h5netcdf.File(tmp_local_or_remote_netcdf, "r") as ds:
        assert ds.attrs._h5attrs.get("_NCProperties", False)


@requires_netCDF4
def test_scales_on_append(tmp_local_netcdf):
    import netCDF4

    # create file with _NCProperties attribute
    with netCDF4.Dataset(tmp_local_netcdf, "w") as ds:
        ds.createDimension("x", 10)

    # append file with netCDF4
    with netCDF4.Dataset(tmp_local_netcdf, "r+") as ds:
        ds.createVariable("test", "i4", ("x",))

    # check scales
    with h5netcdf.File(tmp_local_netcdf, "r") as ds:
        assert ds.variables["test"].attrs._h5attrs.get("DIMENSION_LIST", False)

    # append file with legacyapi
    with legacyapi.Dataset(tmp_local_netcdf, "r+") as ds:
        ds.createVariable("test1", "i4", ("x",))

    # check scales
    with h5netcdf.File(tmp_local_netcdf, "r") as ds:
        assert ds.variables["test1"].attrs._h5attrs.get("DIMENSION_LIST", False)


@requires_netCDF4
def test_create_attach_scales(tmp_local_netcdf, netcdf_write_module):
    # create file with netCDF4
    import netCDF4

    with netCDF4.Dataset(tmp_local_netcdf, "w") as ds:
        ds.createDimension("x", 0)
        ds.createDimension("y", 1)
        ds.createVariable("test", "i4", ("x",))
        ds.variables["test"] = np.ones((10,))

    # append file with netCDF4
    with netcdf_write_module.Dataset(tmp_local_netcdf, "a") as ds:
        ds.createVariable("test1", "i4", ("x",))
        ds.createVariable("y", "i4", ("x", "y"))

    # check scales
    with h5netcdf.File(tmp_local_netcdf, "r") as ds:
        refs = ds._h5group["x"].attrs.get("REFERENCE_LIST", False)
        assert len(refs) == 3
        for (ref, dim), name in zip(refs, ["/test", "/test1", "/_nc4_non_coord_y"]):
            assert dim == 0
            assert ds._root._h5file[ref].name == name


@pytest.mark.parametrize(
    "tmp_local_or_remote_netcdf",
    [
        "testfile.nc",
        pytest.param(
            "hdf5://testfile",
            marks=pytest.mark.xfail(
                reason="Known failure with h5pyd (https://github.com/HDFGroup/h5pyd/issues/306)",
                strict=True,
            ),
        ),
    ],
    indirect=True,
)
def test_detach_scale(tmp_local_or_remote_netcdf):
    with h5netcdf.File(tmp_local_or_remote_netcdf, "w") as ds:
        ds.dimensions["x"] = 2
        ds.dimensions["y"] = 2

    with h5netcdf.File(tmp_local_or_remote_netcdf, "a") as ds:
        ds.create_variable("test", dimensions=("x",), dtype=np.int64)

    with h5netcdf.File(tmp_local_or_remote_netcdf, "r") as ds:
        refs = ds._h5group["x"].attrs.get("REFERENCE_LIST", False)
        assert len(refs) == 1
        for (ref, dim), name in zip(refs, ["/test"]):
            assert dim == 0
            assert ds._root._h5file[ref].name == name

    with h5netcdf.File(tmp_local_or_remote_netcdf, "a") as ds:
        ds.dimensions["x"]._detach_scale()

    with h5netcdf.File(tmp_local_or_remote_netcdf, "r") as ds:
        refs = ds._h5group["x"].attrs.get("REFERENCE_LIST", False)
        assert refs is False or len(refs) == 0


def test_is_scale(tmp_local_or_remote_netcdf):
    with legacyapi.Dataset(tmp_local_or_remote_netcdf, "w") as ds:
        ds.createDimension("x", 10)
    with legacyapi.Dataset(tmp_local_or_remote_netcdf, "r") as ds:
        assert ds.dimensions["x"]._isscale


def test_get_dim_scale_refs(tmp_local_or_remote_netcdf):
    with legacyapi.Dataset(tmp_local_or_remote_netcdf, "w") as ds:
        ds.createDimension("x", 10)
        ds.createVariable("test0", "i8", ("x",))
        ds.createVariable("test1", "i8", ("x",))
    with legacyapi.Dataset(tmp_local_or_remote_netcdf, "r") as ds:
        refs = ds.dimensions["x"]._scale_refs
        assert ds._h5file[refs[0][0]] == ds["test0"]._h5ds
        assert ds._h5file[refs[1][0]] == ds["test1"]._h5ds


def create_netcdf_dimensions(ds, idx):
    # dimension and variable setup is adapted from the blogpost at
    # https://www.unidata.ucar.edu/blogs/developer/en/entry/netcdf4_shared_dimensions
    g = ds.createGroup("dimtest" + str(idx))
    g.createDimension("time", 0)  # time
    g.createDimension("nvec", 5 + idx)  # nvec
    g.createDimension("sample", 2 + idx)  # sample
    g.createDimension("ship", 3 + idx)  # ship
    g.createDimension("ship_strlen", 10)  # ship_strlen
    g.createDimension("collide", 7 + idx)  # collide

    time = g.createVariable("time", "f8", ("time",))
    data = g.createVariable("data", "i8", ("ship", "sample", "time", "nvec"))
    collide = g.createVariable("collide", "i8", ("nvec",))
    non_collide = g.createVariable("non_collide", "i8", ("nvec",))
    ship = g.createVariable("ship", "S1", ("ship", "ship_strlen"))
    sample = g.createVariable("sample", "i8", ("time", "sample"))

    time[:] = np.arange(10 + idx)
    data[:] = np.ones((3 + idx, 2 + idx, 10 + idx, 5 + idx)) * 12.0
    collide[...] = np.arange(5 + idx)
    non_collide[...] = np.arange(5 + idx) + 10
    sample[0 : 2 + idx, : 2 + idx] = np.ones((2 + idx, 2 + idx))
    ship[0] = list("Skiff     ")


def create_h5netcdf_dimensions(ds, idx):
    # dimension and variable setup is adapted from the blogpost at
    # https://www.unidata.ucar.edu/blogs/developer/en/entry/netcdf4_shared_dimensions
    g = ds.create_group("dimtest" + str(idx))
    g.dimensions["time"] = 0  # time
    g.dimensions["nvec"] = 5 + idx  # nvec
    g.dimensions["sample"] = 2 + idx  # sample
    g.dimensions["ship"] = 3 + idx  # ship
    g.dimensions["ship_strlen"] = 10  # ship_strlen
    g.dimensions["collide"] = 7 + idx  # collide

    g.create_variable("time", dimensions=("time",), dtype=np.float64)
    g.create_variable(
        "data", dimensions=("ship", "sample", "time", "nvec"), dtype=np.int64
    )
    g.create_variable("collide", dimensions=("nvec",), dtype=np.int64)
    g.create_variable("non_collide", dimensions=("nvec",), dtype=np.int64)
    g.create_variable("sample", dimensions=("time", "sample"), dtype=np.int64)
    g.create_variable("ship", dimensions=("ship", "ship_strlen"), dtype="S1")

    g.resize_dimension("time", 10 + idx)
    g.variables["time"][:] = np.arange(10 + idx)
    g.variables["data"][:] = np.ones((3 + idx, 2 + idx, 10 + idx, 5 + idx)) * 12.0
    g.variables["collide"][...] = np.arange(5 + idx)
    g.variables["non_collide"][...] = np.arange(5 + idx) + 10
    g.variables["sample"][0 : 2 + idx, : 2 + idx] = np.ones((2 + idx, 2 + idx))
    g.variables["ship"][0] = list("Skiff     ")


def check_netcdf_dimensions(tmp_netcdf, write_module, read_module, backend):
    open_kwargs = {}
    if read_module.__name__ in ["h5netcdf.legacyapi", "netCDF4"]:
        opener = read_module.Dataset
    else:
        opener = h5netcdf.File
    if backend is not None:
        open_kwargs.update(backend=backend)
    with opener(tmp_netcdf, "r", **open_kwargs) as ds:
        if backend is not None:
            assert ds._h5py.__name__ == backend
        for i, grp in enumerate(["dimtest0", "dimtest1"]):
            g = ds.groups[grp]
            assert set(g.dimensions) == {
                "collide",
                "ship_strlen",
                "time",
                "nvec",
                "ship",
                "sample",
            }
            if read_module.__name__ in ["h5netcdf.legacyapi", "h5netcdf"]:
                assert g.dimensions["time"].isunlimited()
                assert g.dimensions["time"].size == 10 + i
                assert not g.dimensions["nvec"].isunlimited()
                assert g.dimensions["nvec"].size == 5 + i
                assert not g.dimensions["sample"].isunlimited()
                assert g.dimensions["sample"].size == 2 + i
                assert not g.dimensions["collide"].isunlimited()
                assert g.dimensions["collide"].size == 7 + i
                assert not g.dimensions["ship"].isunlimited()
                assert g.dimensions["ship"].size == 3 + i
                assert not g.dimensions["ship_strlen"].isunlimited()
                assert g.dimensions["ship_strlen"].size == 10
            else:
                assert g.dimensions["time"].isunlimited()
                assert g.dimensions["time"].size == 10 + i
                assert not g.dimensions["nvec"].isunlimited()
                assert g.dimensions["nvec"].size == 5 + i
                assert not g.dimensions["sample"].isunlimited()
                assert g.dimensions["sample"].size == 2 + i
                assert not g.dimensions["ship"].isunlimited()
                assert g.dimensions["ship"].size == 3 + i
                assert not g.dimensions["ship_strlen"].isunlimited()
                assert g.dimensions["ship_strlen"].size == 10
                assert not g.dimensions["collide"].isunlimited()
                assert g.dimensions["collide"].size == 7 + i

            assert set(g.variables) == {
                "data",
                "collide",
                "non_collide",
                "time",
                "sample",
                "ship",
            }
            assert g.variables["time"].shape == (10 + i,)
            assert g.variables["data"].shape == (3 + i, 2 + i, 10 + i, 5 + i)
            assert g.variables["collide"].shape == (5 + i,)
            assert g.variables["non_collide"].shape == (5 + i,)
            assert g.variables["sample"].shape == (10 + i, 2 + i)
            assert g.variables["ship"].shape == (3 + i, 10)


def write_dimensions(tmp_netcdf, write_module):
    if write_module.__name__ in ["h5netcdf.legacyapi", "netCDF4"]:
        with write_module.Dataset(tmp_netcdf, "w") as ds:
            create_netcdf_dimensions(ds, 0)
            create_netcdf_dimensions(ds, 1)
    else:
        with write_module.File(tmp_netcdf, "w") as ds:
            create_h5netcdf_dimensions(ds, 0)
            create_h5netcdf_dimensions(ds, 1)


def test_dimensions(tmp_local_netcdf, read_write_matrix, backend_module):
    write_module, read_module = read_write_matrix
    write_module = pytest.importorskip(write_module)
    read_module = pytest.importorskip(read_module)
    if backend_module:
        _ = pytest.importorskip(backend_module)
    write_dimensions(tmp_local_netcdf, write_module)
    check_netcdf_dimensions(tmp_local_netcdf, write_module, read_module, backend_module)


def test_no_circular_references(tmp_local_or_remote_netcdf):
    # https://github.com/h5py/h5py/issues/2019
    with h5netcdf.File(tmp_local_or_remote_netcdf, "w") as ds:
        ds.dimensions["x"] = 2
        ds.dimensions["y"] = 2

    gc.collect()
    with h5netcdf.File(tmp_local_or_remote_netcdf, "r") as ds:
        refs = gc.get_referrers(ds)
        for ref in refs:
            print(ref)
        if python_version >= version.parse("3.14"):
            assert len(refs) == 0
        else:
            assert len(refs) == 1


def test_no_circular_references_py314(tmp_local_or_remote_netcdf):
    # https://github.com/h5py/h5py/issues/2019
    with h5netcdf.File(tmp_local_or_remote_netcdf, "w") as ds:
        ds.dimensions["x"] = 2
        ds.dimensions["y"] = 2

    # clean up everything
    gc.collect()
    gc.garbage.clear()

    # use weakref to hold on object
    file_ref = None
    with h5netcdf.File(tmp_local_or_remote_netcdf, "r") as ds:
        file_ref = weakref.ref(ds)

    # clean up
    gc.collect()

    # check garbage list
    if file_ref() is not None:
        print("Uncollectable object:", file_ref())
        print("Potential GC garbage:")
        for obj in gc.garbage:
            print(repr(obj))

    assert file_ref() is None or "<Closed h5netcdf.File>"


def test_expanded_variables_netcdf4(tmp_local_netcdf, netcdf_write_module):
    # partially reimplemented due to performance reason in edge cases
    # https://github.com/h5netcdf/h5netcdf/issues/182

    with netcdf_write_module.Dataset(tmp_local_netcdf, "w") as ds:
        f = ds.createGroup("test")
        f.createDimension("x", None)
        f.createDimension("y", 3)

        dummy1 = f.createVariable("dummy1", float, ("x", "y"))
        dummy2 = f.createVariable("dummy2", float, ("x", "y"))
        dummy3 = f.createVariable("dummy3", float, ("x", "y"))
        dummy4 = f.createVariable("dummy4", float, ("x", "y"))

        dummy1[:] = [[1, 2, 3], [4, 5, 6], [7, 8, 9]]
        # integer index with a keepdims-shaped value
        dummy1[:, 0] = [[1], [4], [7]]
        dummy2[1, :] = [4, 5, 6]
        dummy3[0:2, :] = [[1, 2, 3], [4, 5, 6]]

        # don't mask, since h5netcdf doesn't do masking
        if netcdf_write_module.__name__ == "netCDF4":
            ds.set_auto_mask(False)

        res1 = dummy1[:]
        res2 = dummy2[:]
        res3 = dummy3[:]
        res4 = dummy4[:]

    if has_netCDF4:
        import netCDF4

        with netCDF4.Dataset(tmp_local_netcdf, "r") as ds:
            # don't mask, since h5netcdf doesn't do masking
            if netcdf_write_module == netCDF4:
                ds.set_auto_mask(False)

            f = ds["test"]

            np.testing.assert_allclose(f.variables["dummy1"][:], res1)
            np.testing.assert_allclose(f.variables["dummy1"][1, :], [4.0, 5.0, 6.0])
            np.testing.assert_allclose(f.variables["dummy1"][1:2, :], [[4.0, 5.0, 6.0]])
            assert f.variables["dummy1"].shape == (3, 3)
            np.testing.assert_allclose(f.variables["dummy2"][:], res2)
            np.testing.assert_allclose(f.variables["dummy2"][1, :], [4.0, 5.0, 6.0])
            np.testing.assert_allclose(f.variables["dummy2"][1:2, :], [[4.0, 5.0, 6.0]])
            assert f.variables["dummy2"].shape == (3, 3)
            np.testing.assert_allclose(f.variables["dummy3"][:], res3)
            np.testing.assert_allclose(f.variables["dummy3"][1, :], [4.0, 5.0, 6.0])
            np.testing.assert_allclose(f.variables["dummy3"][1:2, :], [[4.0, 5.0, 6.0]])
            assert f.variables["dummy3"].shape == (3, 3)
            np.testing.assert_allclose(f.variables["dummy4"][:], res4)
            assert f.variables["dummy4"].shape == (3, 3)

    with legacyapi.Dataset(tmp_local_netcdf, "r") as ds:
        f = ds["test"]
        np.testing.assert_allclose(f.variables["dummy1"][:], res1)
        np.testing.assert_allclose(f.variables["dummy1"][1, :], [4.0, 5.0, 6.0])
        np.testing.assert_allclose(f.variables["dummy1"][1:2, :], [[4.0, 5.0, 6.0]])
        np.testing.assert_allclose(f.variables["dummy1"]._h5ds[1, :], [4.0, 5.0, 6.0])
        np.testing.assert_allclose(
            f.variables["dummy1"]._h5ds[1:2, :], [[4.0, 5.0, 6.0]]
        )
        assert f.variables["dummy1"].shape == (3, 3)
        assert f.variables["dummy1"]._h5ds.shape == (3, 3)
        np.testing.assert_allclose(f.variables["dummy2"][:], res2)
        np.testing.assert_allclose(f.variables["dummy2"][1, :], [4.0, 5.0, 6.0])
        np.testing.assert_allclose(f.variables["dummy2"][1:2, :], [[4.0, 5.0, 6.0]])
        assert f.variables["dummy2"].shape == (3, 3)
        assert f.variables["dummy2"]._h5ds.shape == (2, 3)
        np.testing.assert_allclose(f.variables["dummy3"][:], res3)
        np.testing.assert_allclose(f.variables["dummy3"][1, :], [4.0, 5.0, 6.0])
        np.testing.assert_allclose(f.variables["dummy3"][1:2, :], [[4.0, 5.0, 6.0]])
        assert f.variables["dummy3"].shape == (3, 3)
        assert f.variables["dummy3"]._h5ds.shape == (2, 3)
        np.testing.assert_allclose(f.variables["dummy4"][:], res4)
        assert f.variables["dummy4"].shape == (3, 3)
        assert f.variables["dummy4"]._h5ds.shape == (0, 3)

    with h5netcdf.File(tmp_local_netcdf, "r") as ds:
        f = ds["test"]
        np.testing.assert_allclose(f.variables["dummy1"][:], res1)
        np.testing.assert_allclose(f.variables["dummy1"][:, :], res1)
        np.testing.assert_allclose(f.variables["dummy1"][1, :], [4.0, 5.0, 6.0])
        np.testing.assert_allclose(f.variables["dummy1"][1:2, :], [[4.0, 5.0, 6.0]])
        assert f.variables["dummy1"].shape == (3, 3)
        assert f.variables["dummy1"]._h5ds.shape == (3, 3)
        np.testing.assert_allclose(f.variables["dummy2"][:], res2)
        np.testing.assert_allclose(f.variables["dummy2"][1, :], [4.0, 5.0, 6.0])
        np.testing.assert_allclose(f.variables["dummy2"][1:2, :], [[4.0, 5.0, 6.0]])
        assert f.variables["dummy2"].shape == (3, 3)
        assert f.variables["dummy2"]._h5ds.shape == (2, 3)
        np.testing.assert_allclose(f.variables["dummy3"][:], res3)
        np.testing.assert_allclose(f.variables["dummy3"][1, :], [4.0, 5.0, 6.0])
        np.testing.assert_allclose(f.variables["dummy3"][1:2, :], [[4.0, 5.0, 6.0]])
        assert f.variables["dummy3"].shape == (3, 3)
        assert f.variables["dummy3"]._h5ds.shape == (2, 3)
        np.testing.assert_allclose(f.variables["dummy4"][:], res4)
        assert f.variables["dummy4"].shape == (3, 3)
        assert f.variables["dummy4"]._h5ds.shape == (0, 3)


@requires_netCDF4
@requires_h5py
@pytest.mark.parametrize("api", [h5netcdf.File, legacyapi.Dataset])
@pytest.mark.parametrize(
    "key",
    [
        -1,
        -2,
        slice(None, -1),
        slice(-2, 4),
        slice(-5, -1),
        [-2, -1],
        np.array([-2, -1]),
        slice(None, 2),
    ],
)
def test_negative_indexing_of_padded_variables(tmp_local_netcdf, api, key):
    """Negative indices use the shared dimension, including its unwritten tail."""
    import netCDF4

    with netCDF4.Dataset(tmp_local_netcdf, "w") as ds:
        ds.createDimension("time", None)
        ds.createVariable("time", "i8", ("time",))[:] = np.arange(6)
        variable = ds.createVariable("sensor", "f8", ("time",), fill_value=-999)
        variable[:3] = [11, 12, 13]

    with netCDF4.Dataset(tmp_local_netcdf) as ds:
        ds.set_auto_mask(False)
        expected = ds["sensor"][key]

    with api(tmp_local_netcdf, backend="h5py") as ds:
        assert ds["sensor"].shape == (6,)
        np.testing.assert_array_equal(ds["sensor"][key], expected)


_PADDED_READ_KEYS = [
    slice(None),
    slice(1, 4),
    slice(None, 2),
    0,
    -1,
    [0, 3],
    np.array([True, False, False, True, False]),
]


@requires_netCDF4
@requires_h5py
@pytest.mark.parametrize("api", [h5netcdf.File, legacyapi.Dataset])
@pytest.mark.parametrize("key", _PADDED_READ_KEYS)
@pytest.mark.parametrize("name", ["char", "char_fill", "compound", "vlen"])
def test_padded_read_of_non_numeric_variables(tmp_local_netcdf, api, key, name):
    """Unwritten records are returned as fillvalue for all types."""
    import netCDF4

    with netCDF4.Dataset(tmp_local_netcdf, "w") as ds:
        ds.createDimension("time", None)
        ds.createDimension("x", 2)
        ds.createVariable("time", "i8", ("time",))[:] = np.arange(5)
        chars = np.array([[b"a", b"b"], [b"c", b"d"]], "S1")
        ds.createVariable("char", "S1", ("time", "x"))[:2] = chars
        ds.createVariable("char_fill", "S1", ("time", "x"), fill_value=b"*")[:2] = chars
        dtype = np.dtype([("number", "f4"), ("text", "S1", (4,))])
        ctype = ds.createCompoundType(dtype, "compound_t")
        records = np.array([(1, b"ab"), (2, b"cde")], ctype.dtype_view)
        ds.createVariable("compound", ctype, ("time",))[:2] = records
        vltype = ds.createVLType("i4", "vlen_t")
        variable = ds.createVariable("vlen", vltype, ("time",))
        variable[0] = np.array([1, 2], "i4")
        variable[1] = np.array([3], "i4")

    # netCDF4 1.5.8 crashes when it reads the unwritten compound records
    if name == "compound":
        expected = np.zeros(5, records.dtype)
        expected[:2] = records
    elif name == "vlen":
        expected = np.empty(5, object)
        expected[:] = [np.array(v, "i4") for v in ([1, 2], [3], [], [], [])]
    else:
        expected = np.full((5, 2), b"*" if name == "char_fill" else b"", "S1")
        expected[:2] = chars
    expected = expected[key]

    with api(tmp_local_netcdf, "r", backend="h5py") as ds:
        assert ds[name].shape[0] == 5
        result = ds[name][key]
        assert np.shape(result) == np.shape(expected)
        if name == "vlen" and expected.dtype == object:
            for res, exp in zip(result, expected):
                np.testing.assert_array_equal(res, exp)
        else:
            np.testing.assert_array_equal(result, expected)


@requires_netCDF4
@pytest.mark.parametrize("backend", ["h5py", "pyfive"])
@pytest.mark.parametrize("decode", [True, False])
@pytest.mark.parametrize("fillvalue", [None, "missé"])
@pytest.mark.parametrize("key", _PADDED_READ_KEYS)
def test_padded_read_of_string_variables(
    tmp_local_netcdf, backend, decode, fillvalue, key
):
    """Unwritten records of string variables are returned as fillvalue."""
    import netCDF4

    pytest.importorskip(backend)

    with netCDF4.Dataset(tmp_local_netcdf, "w") as ds:
        ds.createDimension("time", None)
        ds.createVariable("time", "i8", ("time",))[:] = np.arange(5)
        variable = ds.createVariable("text", str, ("time",), fill_value=fillvalue)
        variable[:2] = np.array(["ä", "b"], dtype=object)

    fill = fillvalue or ""
    expected = np.array(["ä", "b", fill, fill, fill], dtype=object)
    if not decode and backend == "h5py":
        # pyfive always returns decoded strings
        expected = np.array([v.encode() for v in expected], dtype=object)

    with h5netcdf.File(
        tmp_local_netcdf, "r", backend=backend, decode_vlen_strings=decode
    ) as ds:
        assert ds["text"].shape == (5,)
        result = ds["text"][key]
        assert np.shape(result) == np.shape(expected[key])
        np.testing.assert_array_equal(result, expected[key])

    if decode:
        with legacyapi.Dataset(tmp_local_netcdf, "r", backend=backend) as ds:
            np.testing.assert_array_equal(ds["text"][key], expected[key])


@requires_h5py
@pytest.mark.parametrize("backend", ["h5py", "pyfive"])
@pytest.mark.parametrize(
    "dtype", ["S1", "S4", "V4", [("number", "i4"), ("text", "S2")]]
)
def test_padded_read_without_fillvalue(tmp_local_netcdf, backend, dtype):
    """Unwritten records are zero bytes if the file defines no fillvalue."""
    pytest.importorskip(backend)
    dtype = np.dtype(dtype)
    expected = np.zeros(5, dtype)
    expected[:2] = np.frombuffer(b"a" * 2 * dtype.itemsize, dtype)

    with h5netcdf.File(tmp_local_netcdf, "w", invalid_netcdf=True) as ds:
        ds.dimensions["time"] = None
        ds.resize_dimension("time", 5)
        group = ds._h5group
        dataset = group.create_dataset("v", (2,), dtype, maxshape=(None,), chunks=True)
        dataset[:] = expected[:2]
        dataset.dims[0].attach_scale(group["time"])

    with h5netcdf.File(tmp_local_netcdf, "r", backend=backend) as ds:
        assert ds["v"].shape == (5,)
        result = ds["v"][:]
        assert result.dtype == dtype
        assert result.tobytes() == expected.tobytes()
        assert ds["v"][3].tobytes() == expected[3].tobytes()


@pytest.mark.parametrize(
    "key, shape",
    [
        ((3, slice(None), [0, 1]), (3, 2)),
        (([0, 3], slice(None), 1), (2, 3)),
        ((slice(None), 1, [0, 3]), (4, 2)),
        ((..., [0, 1]), (4, 3, 2)),
    ],
)
def test_axis_order_of_padded_variables(
    tmp_local_netcdf, netcdf_write_module, key, shape
):
    """Combining an integer and a list keeps the order of the dimensions."""
    values = np.full((4, 3, 4), -1.0)
    values[:2] = np.arange(24).reshape(2, 3, 4)

    with netcdf_write_module.Dataset(tmp_local_netcdf, "w") as ds:
        ds.createDimension("time", None)
        ds.createDimension("y", 3)
        ds.createDimension("x", 4)
        ds.createVariable("time", "i8", ("time",))[:] = np.arange(4)
        variable = ds.createVariable("v", "f8", ("time", "y", "x"), fill_value=-1)
        variable[:2] = values[:2]

    # select along each dimension on its own
    expected = values
    for axis in (2, 1, 0):
        index = (key if key[0] is not Ellipsis else (slice(None),) * 2 + key[1:])[axis]
        expected = expected[(slice(None),) * axis + (index,)]
    assert expected.shape == shape

    with h5netcdf.File(tmp_local_netcdf, "r") as ds:
        np.testing.assert_array_equal(ds["v"][key], expected)


@requires_h5py
def test_padded_read_of_vlen_without_fillvalue(tmp_local_netcdf):
    """Unwritten records are empty arrays if the file defines no fillvalue."""
    with h5netcdf.File(tmp_local_netcdf, "w", invalid_netcdf=True) as ds:
        ds.dimensions["time"] = None
        ds.resize_dimension("time", 3)
        group = ds._h5group
        dtype = ds._h5py.vlen_dtype(np.dtype("i4"))
        dataset = group.create_dataset("v", (1,), dtype, maxshape=(None,), chunks=True)
        dataset[0] = np.array([1, 2], "i4")
        dataset.dims[0].attach_scale(group["time"])

    with h5netcdf.File(tmp_local_netcdf, "r", backend="h5py") as ds:
        result = ds["v"][:]
        assert [list(record) for record in result] == [[1, 2], [], []]
        assert ds["v"][2].dtype == np.dtype("i4")


@requires_h5py
@pytest.mark.parametrize("valid", [True, False])
def test_padded_read_of_vlen_with_fillvalue(tmp_local_netcdf, valid):
    """The fillvalue is read from the attribute, h5py can't read the HDF5 one."""
    with h5netcdf.File(tmp_local_netcdf, "w", invalid_netcdf=True) as ds:
        ds.dimensions["time"] = None
        ds.resize_dimension("time", 3)
        group = ds._h5group
        dtype = ds._h5py.vlen_dtype(np.dtype("i4"))
        dataset = group.create_dataset("v", (1,), dtype, maxshape=(None,), chunks=True)
        dataset[0] = np.array([1, 2], "i4")
        dataset.dims[0].attach_scale(group["time"])
        if valid:
            fillvalue = np.empty(1, dtype=dtype)
            fillvalue[0] = np.array([7, 8, 9], "i4")
            dataset.attrs.create("_FillValue", fillvalue, dtype=dtype)
        else:
            dataset.attrs["_FillValue"] = np.int32(7)

    expected = [7, 8, 9] if valid else []
    with h5netcdf.File(tmp_local_netcdf, "r", backend="h5py") as ds:
        result = ds["v"][:]
        assert [list(record) for record in result] == [[1, 2], expected, expected]
        assert list(ds["v"][2]) == expected


@requires_h5py
def test_padded_read_of_compound_with_string(tmp_local_netcdf):
    """Compounds with a variable-length member also use the attribute."""
    with h5netcdf.File(tmp_local_netcdf, "w", invalid_netcdf=True) as ds:
        ds.dimensions["time"] = None
        ds.resize_dimension("time", 3)
        group = ds._h5group
        dtype = np.dtype([("n", "i4"), ("s", ds._h5py.string_dtype())])
        dataset = group.create_dataset("v", (1,), dtype, maxshape=(None,), chunks=True)
        dataset[0] = np.array((1, "a"), dtype)
        dataset.dims[0].attach_scale(group["time"])
        fillvalue = np.array([(5, "fill")], dtype)
        dataset.attrs.create("_FillValue", fillvalue, dtype=dtype)

    with h5netcdf.File(tmp_local_netcdf, "r", backend="h5py") as ds:
        assert ds["v"][:].tolist() == [(1, b"a"), (5, b"fill"), (5, b"fill")]


@requires_netCDF4
@requires_h5py
def test_two_lists_on_padded_variables(tmp_local_netcdf):
    """Two lists select along each dimension, like in netCDF4-python."""
    import netCDF4

    with netCDF4.Dataset(tmp_local_netcdf, "w") as ds:
        ds.createDimension("time", None)
        ds.createDimension("x", 3)
        ds.createVariable("time", "i8", ("time",))[:] = np.arange(4)
        variable = ds.createVariable("v", "i4", ("time", "x"), fill_value=-1)
        variable[:2] = [[0, 1, 2], [3, 4, 5]]

    with h5netcdf.File(tmp_local_netcdf, "r") as ds:
        np.testing.assert_array_equal(ds["v"][[0, 3], [1, 2]], [[1, 2], [-1, -1]])


@pytest.mark.parametrize(
    "key, expected",
    [
        (-1, [1, 2, 3, -1, 9]),
        (-2, [1, 2, 3, 9, -1]),
        (slice(-3, -1), [1, 2, 9, 9, -1]),
        (np.int64(-1), [1, 2, 3, -1, 9]),
    ],
)
def test_negative_index_write_unlimited(
    tmp_local_netcdf, netcdf_write_module, key, expected
):
    """Negative write indices count from the end of the shared dimension."""
    with netcdf_write_module.Dataset(tmp_local_netcdf, "w") as ds:
        ds.createDimension("time", None)
        ds.createVariable("time", "i4", ("time",))[:5] = np.arange(5)
        variable = ds.createVariable("sensor", "i4", ("time",), fill_value=-1)
        variable[:3] = [1, 2, 3]
        variable[key] = 9 if isinstance(key, slice) else [9]
        with pytest.raises(IndexError):
            variable[-6] = 9
        if netcdf_write_module.__name__ == "netCDF4":
            variable.set_auto_mask(False)
        np.testing.assert_array_equal(variable[:], expected)


@pytest.mark.parametrize("start, batch", [(2, [10]), (2, [10, 11]), (4, [])])
def test_append_open_ended_slice(tmp_local_netcdf, netcdf_write_module, start, batch):
    with netcdf_write_module.Dataset(tmp_local_netcdf, "w") as ds:
        ds.createDimension("time", None)
        time = ds.createVariable("time", "i4", ("time",))
        time[:] = [0, 1]
        time[start:] = batch

    with netcdf_write_module.Dataset(tmp_local_netcdf) as ds:
        np.testing.assert_array_equal(ds["time"][:], [0, 1, *batch])


def test_open_ended_slice_with_gap(tmp_local_netcdf, netcdf_write_module):
    with netcdf_write_module.Dataset(tmp_local_netcdf, "w") as ds:
        ds.createDimension("time", None)
        time = ds.createVariable("time", "i4", ("time",), fill_value=-1)
        time[:] = [0, 1]
        time[4:] = [10, 11]

    with netcdf_write_module.Dataset(tmp_local_netcdf) as ds:
        time = ds["time"]
        if netcdf_write_module.__name__ == "netCDF4":
            time.set_auto_mask(False)
        np.testing.assert_array_equal(time[:], [0, 1, -1, -1, 10, 11])


@pytest.mark.parametrize("value", [9, [9]])
def test_negative_index_write_empty_unlimited_dimension(
    tmp_local_netcdf, netcdf_write_module, value
):
    with netcdf_write_module.Dataset(tmp_local_netcdf, "w") as ds:
        ds.createDimension("time", None)
        variable = ds.createVariable("sensor", "i4", ("time",), fill_value=-1)
        with pytest.raises(IndexError):
            variable[-1] = value
        assert variable.shape == (0,)


def test_negative_slice_write_does_not_resize_unlimited_dimension(
    tmp_local_netcdf, netcdf_write_module
):
    with netcdf_write_module.Dataset(tmp_local_netcdf, "w") as ds:
        ds.createDimension("time", None)
        variable = ds.createVariable("sensor", "i4", ("time",), fill_value=-1)
        variable[:] = [0, 1]
        with pytest.raises(IndexError):
            variable[-3:] = [9, 8, 7]
        assert variable.shape == (2,)
        np.testing.assert_array_equal(variable[:], [0, 1])


@requires_h5py
def test_legacy_scalar_write_indexing(tmp_local_netcdf):
    with legacyapi.Dataset(tmp_local_netcdf, "w", backend="h5py") as ds:
        scalar = ds.createVariable("scalar", "i4", ())
        for key, value in [((), 1), (Ellipsis, 2), (slice(None), 3)]:
            scalar[key] = value
            assert scalar[()] == value

        for key in (-1, 0, 2000, np.int64(0), (0,), [0], np.array([0])):
            with pytest.raises(IndexError):
                scalar[key] = 9

    with legacyapi.Dataset(tmp_local_netcdf, "r", backend="h5py") as ds:
        assert ds["scalar"][()] == 3


# https://github.com/h5netcdf/h5netcdf/issues/136
@requires_h5py_ge_3_7_0
@requires_netCDF4
def test_creation_with_h5netcdf_edit_with_netcdf4(tmp_local_netcdf):
    # In version 0.12.0, the wrong file creation attributes were used
    # making netcdf4 unable to open files created by h5netcdf
    # https://github.com/h5netcdf/h5netcdf/issues/128
    import netCDF4

    with h5netcdf.File(tmp_local_netcdf, "w") as the_file:
        the_file.dimensions = {"x": 5}
        variable = the_file.create_variable("hello", ("x",), float)
        variable[...] = 5

    with netCDF4.Dataset(tmp_local_netcdf, mode="a") as the_file:
        variable = the_file["hello"]
        np.testing.assert_array_equal(variable[...].data, 5)
        # Edit an existing variable
        variable[:3] = 2

        # Create a new variable
        variable = the_file.createVariable("goodbye", float, ("x",))
        variable[...] = 10

    with h5netcdf.File(tmp_local_netcdf, "a") as the_file:
        # Ensure edited variable is consistent with the expected data
        variable = the_file["hello"]
        np.testing.assert_array_equal(variable[...].data, [2, 2, 2, 5, 5])

        # Ensure new variable is accessible
        variable = the_file["goodbye"]
        np.testing.assert_array_equal(variable[...].data, 10)


def test_track_order_specification(tmp_local_netcdf):
    # While netcdf4-c has historically only allowed track_order to be True
    # There doesn't seem to be a good reason for this
    # https://github.com/Unidata/netcdf-c/issues/2054 historically, h5netcdf
    # has not specified this parameter (leaving it implicitly as False)
    # We want to make sure we allow both here
    with h5netcdf.File(tmp_local_netcdf, "w", track_order=False):
        pass

    with h5netcdf.File(tmp_local_netcdf, "w", track_order=True):
        pass


# This should always work with the default file opening settings
# https://github.com/h5netcdf/h5netcdf/issues/136#issuecomment-1017457067
def test_more_than_7_attr_creation(tmp_local_netcdf):
    with h5netcdf.File(tmp_local_netcdf, "w") as h5file:
        for i in range(100):
            h5file.attrs[f"key{i}"] = i
            h5file.attrs[f"key{i}"] = 0


# Add a test that is supposed to fail in relation to issue #136
# We choose to monitor when h5py will have fixed their issue in our test suite
# to enhance maintainability
# https://github.com/h5netcdf/h5netcdf/issues/136#issuecomment-1017457067
@pytest.mark.parametrize("track_order", [False, True])
def test_more_than_7_attr_creation_track_order(tmp_local_or_remote_netcdf, track_order):
    with h5netcdf.File(
        tmp_local_or_remote_netcdf, "w", track_order=track_order
    ) as h5file:
        for i in range(100):
            h5file.attrs[f"key{i}"] = i
            h5file.attrs[f"key{i}"] = 0


@requires_netCDF4
def test_group_names(tmp_local_netcdf, local_backend):
    import netCDF4

    # https://github.com/h5netcdf/h5netcdf/issues/68
    with netCDF4.Dataset(tmp_local_netcdf, mode="w") as ds:
        for i in range(10):
            ds = ds.createGroup(f"group{i:02d}")

    with netCDF4.Dataset(tmp_local_netcdf, "r") as ds:
        assert ds.name == "/"
        name = ""
        for i in range(10):
            name = "/".join([name, f"group{i:02d}"])
            assert ds[name].name == name.split("/")[-1]

    with legacyapi.Dataset(tmp_local_netcdf, "r", backend=local_backend) as ds:
        assert ds.name == "/"
        name = ""
        for i in range(10):
            name = "/".join([name, f"group{i:02d}"])
            assert ds[name].name == name.split("/")[-1]

    with h5netcdf.File(tmp_local_netcdf, "r", backend=local_backend) as ds:
        assert ds.name == "/"
        name = ""
        for i in range(10):
            name = "/".join([name, f"group{i:02d}"])
            assert ds[name].name == name


@requires_netCDF4
def test_legacyapi_nested_group_dimensions_and_variables(
    tmp_local_netcdf, local_backend
):
    import netCDF4

    # legacyapi Group.name is the short name, it must not be used as HDF5 path
    with netCDF4.Dataset(tmp_local_netcdf, mode="w") as ds:
        ds.createDimension("t", 2)
        grp = ds.createGroup("a").createGroup("b")
        grp.createDimension("x", 3)
        v = grp.createVariable("v", "i4", ("t", "x"))
        v[:] = np.arange(6).reshape(2, 3)

    with netCDF4.Dataset(tmp_local_netcdf, "r") as ds:
        grp = ds["a"]["b"]
        assert grp.name == "b"
        assert len(grp.dimensions["x"]) == 3
        assert grp.variables["v"].dimensions == ("t", "x")
        np.testing.assert_array_equal(grp.variables["v"][:], np.arange(6).reshape(2, 3))
        assert grp.variables["v"].name == "v"
        assert grp.dimensions["x"].name == "x"

    with legacyapi.Dataset(tmp_local_netcdf, "r", backend=local_backend) as ds:
        grp = ds["a"]["b"]
        assert grp.name == "b"
        assert len(grp.dimensions["x"]) == 3
        assert grp.variables["v"].dimensions == ("t", "x")
        np.testing.assert_array_equal(grp.variables["v"][:], np.arange(6).reshape(2, 3))
        assert grp.variables["v"].name == "v"
        assert grp.dimensions["x"].name == "x"

    with legacyapi.Dataset(tmp_local_netcdf, "w") as ds:
        ds.createDimension("t", 2)
        grp = ds.createGroup("a").createGroup("b")
        grp.createDimension("x", 3)
        v = grp.createVariable("v", "i4", ("t", "x"))
        v[:] = np.arange(6).reshape(2, 3)

    with netCDF4.Dataset(tmp_local_netcdf, "r") as ds:
        grp = ds["a"]["b"]
        assert grp.name == "b"
        v = ds["a/b/v"]
        assert v.dimensions == ("t", "x")
        np.testing.assert_array_equal(v[:], np.arange(6).reshape(2, 3))
        assert grp.variables["v"].name == "v"
        assert grp.dimensions["x"].name == "x"

    # a top-level group with the same name must not be used instead
    with netCDF4.Dataset(tmp_local_netcdf, mode="w") as ds:
        ds.createGroup("b").createVariable("v", "i4", ())[...] = 111
        ds.createGroup("a").createGroup("b").createVariable("v", "i4", ())[...] = 222

    with legacyapi.Dataset(tmp_local_netcdf, "a") as ds:
        v = ds["a"]["b"].variables["v"]
        assert v[...] == 222
        v[...] = 999

    with netCDF4.Dataset(tmp_local_netcdf, "r") as ds:
        assert ds["b/v"][...] == 111
        assert ds["a/b/v"][...] == 999


@pytest.mark.parametrize("datatype", [">i2", "<i2", ">f4", "<f4", ">f8", "<f8"])
@pytest.mark.parametrize("endian", ["native", "little", "big"])
def test_legacyapi_explicit_dtype_endian(
    write_backend, read_backend, tmp_backend_netcdf, datatype, endian
):
    values = np.array([1, -2, 3, 4], dtype=datatype)
    with legacyapi.Dataset(tmp_backend_netcdf, "w", backend=write_backend) as ds:
        ds.createDimension("x", len(values))
        variable = ds.createVariable("values", values.dtype, ("x",), endian=endian)
        variable[:] = values

    order = {"native": "=", "little": "<", "big": ">"}[endian]
    expected_dtype = np.dtype(order + datatype[1:])
    h5 = get_backend_module(read_backend)
    with h5.File(tmp_backend_netcdf, "r") as ds:
        assert ds["values"].dtype == expected_dtype
        np.testing.assert_array_equal(ds["values"][:], values)


@pytest.mark.parametrize("datatype", [">i2", "<i2", ">f4", "<f4", ">f8", "<f8"])
@pytest.mark.parametrize("endian", ["native", "little", "big"])
def test_netcdf4_explicit_dtype_endian(
    tmp_local_netcdf, netcdf_write_module, netcdf_read_module, datatype, endian
):
    values = np.array([1, -2, 3, 4], dtype=datatype)
    with netcdf_write_module.Dataset(tmp_local_netcdf, "w") as ds:
        ds.createDimension("x", len(values))
        variable = ds.createVariable("values", values.dtype, ("x",), endian=endian)
        variable[:] = values

    order = {"native": "=", "little": "<", "big": ">"}[endian]
    expected_dtype = np.dtype(order + datatype[1:])

    reader = netcdf_read_module
    open_dataset = getattr(reader, "Dataset", None) or reader.File

    with open_dataset(tmp_local_netcdf, "r") as ds:
        assert ds["values"].dtype == expected_dtype
        np.testing.assert_array_equal(ds["values"][:], values)


def test_legacyapi_endianess(write_backend, read_backend, tmp_backend_netcdf):
    # https://github.com/h5netcdf/h5netcdf/issues/15
    big = legacyapi._check_return_dtype_endianess("big")
    little = legacyapi._check_return_dtype_endianess("little")
    native = legacyapi._check_return_dtype_endianess("native")

    with legacyapi.Dataset(tmp_backend_netcdf, "w", backend=write_backend) as ds:
        ds.createDimension("x", 4)
        # test creating variable using endian keyword argument
        v = ds.createVariable("big", int, ("x"), endian="big")
        v[...] = 65533
        v = ds.createVariable("little", int, ("x"), endian="little")
        v[...] = 65533
        v = ds.createVariable("native", int, ("x"), endian="native")
        v[...] = 65535

    h5 = get_backend_module(read_backend)
    with h5.File(tmp_backend_netcdf, "r") as ds:
        assert ds["big"].dtype.byteorder == big
        assert ds["little"].dtype.byteorder == little
        assert ds["native"].dtype.byteorder == native

    with h5netcdf.File(tmp_backend_netcdf, "r", backend=read_backend) as ds:
        assert ds["big"].dtype.byteorder == big
        assert ds["little"].dtype.byteorder == little
        assert ds["native"].dtype.byteorder == native

    with legacyapi.Dataset(tmp_backend_netcdf, "r", backend=read_backend) as ds:
        assert ds["big"].dtype.byteorder == big
        assert ds["little"].dtype.byteorder == little
        assert ds["native"].dtype.byteorder == native

    if not tmp_backend_netcdf.startswith(remote_h5) and has_netCDF4:
        import netCDF4

        with netCDF4.Dataset(tmp_backend_netcdf, "r") as ds:
            assert ds["big"].dtype.byteorder == big
            assert ds["little"].dtype.byteorder == little
            assert ds["native"].dtype.byteorder == native


def test_bool_slicing_length_one_dim(tmp_local_netcdf, local_backend):
    # see https://github.com/h5netcdf/h5netcdf/issues/23
    with h5netcdf.File(tmp_local_netcdf, "w") as ds:
        ds.dimensions = {"x": 1, "y": 2}
        v = ds.create_variable("hello", ("x", "y"), "float")
        v[:] = np.ones((1, 2))

    bool_slice = np.array([1], dtype=bool)

    # works for legacy API
    with legacyapi.Dataset(tmp_local_netcdf, "a") as ds:
        data = ds["hello"][bool_slice, :]
        np.testing.assert_equal(data, np.ones((1, 2)))
        ds["hello"][bool_slice, :] = np.zeros((1, 2))
        data = ds["hello"][bool_slice, :]
        np.testing.assert_equal(data, np.zeros((1, 2)))

    # regression test
    # https://github.com/h5py/h5py/pull/2079
    # https://github.com/h5netcdf/h5netcdf/pull/125/
    with h5netcdf.File(tmp_local_netcdf, "r", backend=local_backend) as ds:
        ds["hello"][bool_slice, :]


def test_fancy_indexing(tmp_local_or_remote_netcdf):
    # regression test for https://github.com/pydata/xarray/issues/7154
    with h5netcdf.legacyapi.Dataset(tmp_local_or_remote_netcdf, "w") as ds:
        ds.createDimension("x", None)
        ds.createDimension("y", None)
        ds.createVariable("hello", int, ("x", "y"), fill_value=0)
        ds["hello"][:5, :10] = np.arange(5 * 10, dtype="int").reshape((5, 10))
        ds.createVariable("hello2", int, ("x", "y"))
        ds["hello2"][:10, :20] = np.arange(10 * 20, dtype="int").reshape((10, 20))

    with legacyapi.Dataset(tmp_local_or_remote_netcdf, "a") as ds:
        np.testing.assert_array_equal(ds["hello"][1, [7, 8, 9]], [17, 18, 19])
        np.testing.assert_array_equal(ds["hello"][1, [9, 10, 11]], [19, 0, 0])
        np.testing.assert_array_equal(ds["hello"][1, slice(9, 12)], [19, 0, 0])
        np.testing.assert_array_equal(ds["hello"][[2, 3, 4], 1], [21, 31, 41])
        np.testing.assert_array_equal(ds["hello"][[4, 5, 6], 1], [41, 0, 0])
        np.testing.assert_array_equal(ds["hello"][slice(4, 7), 1], [41, 0, 0])

        # test empty slices
        # regression test for https://github.com/pydata/xarray/pull/10870
        empty = np.empty(0, dtype="int64")
        np.testing.assert_array_equal(ds["hello"][1, []], empty)
        np.testing.assert_array_equal(ds["hello"][1, np.array([], dtype="int")], empty)
        np.testing.assert_array_equal(ds["hello"][1, slice(0, 0)], empty)


def test_h5py_chunking(tmp_local_netcdf):
    with h5netcdf.File(tmp_local_netcdf, "w") as ds:
        ds.dimensions = {"x": 10, "y": 10, "z": 10, "t": None}

        v = ds.create_variable(
            "hello", ("x", "y", "z", "t"), "float", chunking_heuristic="h5py"
        )
        chunks_h5py = v.chunks

        ds.resize_dimension("t", 4)
        v = ds.create_variable(
            "hello3", ("x", "y", "z", "t"), "float", chunking_heuristic="h5py"
        )
        chunks_resized = v.chunks

    # cases above should be equivalent to a fixed dimension with appropriate size
    with h5netcdf.File(tmp_local_netcdf, "w") as ds:
        ds.dimensions = {"x": 10, "y": 10, "z": 10, "t": 1024}

        v = ds.create_variable(
            "hello",
            ("x", "y", "z", "t"),
            "float",
            chunks=True,
            chunking_heuristic="h5py",
        )
        chunks_true = v.chunks

    with h5netcdf.File(tmp_local_netcdf, "w") as ds:
        ds.dimensions = {"x": 10, "y": 10, "z": 10, "t": 4}

        v = ds.create_variable(
            "hello",
            ("x", "y", "z", "t"),
            "float",
            chunks=True,
            chunking_heuristic="h5py",
        )
        chunks_true_resized = v.chunks

    assert chunks_h5py == chunks_true
    assert chunks_resized == chunks_true_resized


def test_h5netcdf_chunking(tmp_local_netcdf):
    # produces much smaller chunks for unsized dimensions
    with h5netcdf.File(tmp_local_netcdf, "w") as ds:
        ds.dimensions = {"x": 10, "y": 10, "z": 10, "t": None}
        v = ds.create_variable(
            "hello", ("x", "y", "z", "t"), "float", chunking_heuristic="h5netcdf"
        )
        chunks_h5netcdf = v.chunks

    assert chunks_h5netcdf == (10, 10, 10, 1)

    # should produce chunks > 1 for small fixed dims
    with h5netcdf.File(tmp_local_netcdf, "w") as ds:
        ds.dimensions = {"x": 10, "t": None}
        v = ds.create_variable(
            "hello", ("x", "t"), "float", chunking_heuristic="h5netcdf"
        )
        chunks_h5netcdf = v.chunks

    assert chunks_h5netcdf == (10, 128)

    # resized unlimited dimensions should be treated like fixed dims
    with h5netcdf.File(tmp_local_netcdf, "w") as ds:
        ds.dimensions = {"x": 10, "y": 10, "z": 10, "t": None}
        ds.resize_dimension("t", 10)
        v = ds.create_variable(
            "hello", ("x", "y", "z", "t"), "float", chunking_heuristic="h5netcdf"
        )
        chunks_h5netcdf = v.chunks

    assert chunks_h5netcdf == (5, 5, 5, 10)


def test_create_invalid_netcdf_catch_error(tmp_local_or_remote_netcdf):
    # see https://github.com/h5netcdf/h5netcdf/issues/138
    with h5netcdf.File(tmp_local_or_remote_netcdf, "w") as f:
        try:
            f.create_variable("test", ("x", "y"), data=np.ones((10, 10), dtype="bool"))
        except CompatibilityError:
            pass
        assert repr(f.dimensions) == "<h5netcdf.Dimensions: >"


@requires_netCDF4
def test_dimensions_in_parent_groups(tmpdir, local_backend):
    import netCDF4

    nc4_file = str(tmpdir.join("test_netcdf.nc"))
    leg_file = str(tmpdir.join("test_legacy.nc"))
    with netCDF4.Dataset(nc4_file, mode="w") as ds:
        ds0 = ds
        for i in range(10):
            ds = ds.createGroup(f"group{i:02d}")
        ds0.createDimension("x", 10)
        ds0.createDimension("y", 20)
        ds0["group00"].createVariable("test", float, ("x", "y"))
        var = ds0["group00"].createVariable("x", float, ("x", "y"))
        var[:] = np.ones((10, 20))

    with legacyapi.Dataset(leg_file, mode="w") as ds:
        ds0 = ds
        for i in range(10):
            ds = ds.createGroup(f"group{i:02d}")
        ds0.createDimension("x", 10)
        ds0.createDimension("y", 20)
        ds0["group00"].createVariable("test", float, ("x", "y"))
        var = ds0["group00"].createVariable("x", float, ("x", "y"))
        var[:] = np.ones((10, 20))

    with h5netcdf.File(nc4_file, mode="r", backend=local_backend) as ds0:
        with h5netcdf.File(leg_file, mode="r", backend=local_backend) as ds1:
            assert repr(ds0.dimensions["x"]) == repr(ds1.dimensions["x"])
            assert repr(ds0.dimensions["y"]) == repr(ds1.dimensions["y"])
            assert repr(ds0["group00"]) == repr(ds1["group00"])
            assert repr(ds0["group00"]["test"]) == repr(ds1["group00"]["test"])
            assert repr(ds0["group00"]["x"]) == repr(ds1["group00"]["x"])


@requires_h5py
def test_array_attributes(write_backend, read_backend, tmp_backend_netcdf):
    import h5py

    with h5netcdf.File(tmp_backend_netcdf, "w", backend=write_backend) as ds:
        dt = h5py.string_dtype("utf-8")
        unicode = "unicodé"
        ds.attrs["unicode"] = unicode
        ds.attrs["unicode_0dim"] = np.array(unicode, dtype=dt)
        ds.attrs["unicode_1dim"] = np.array([unicode], dtype=dt)
        ds.attrs["unicode_arrary"] = np.array([unicode, "foobár"], dtype=dt)
        ds.attrs["unicode_list"] = [unicode]

        dt = h5py.string_dtype("ascii")
        # if dtype is ascii it's irrelevant if the data is provided as bytes or string
        ascii = "ascii"
        ds.attrs["ascii"] = ascii
        ds.attrs["ascii_0dim"] = np.array(ascii, dtype=dt)
        ds.attrs["ascii_1dim"] = np.array([ascii], dtype=dt)
        ds.attrs["ascii_array"] = np.array([ascii, "foobar"], dtype=dt)
        ds.attrs["ascii_list"] = [ascii]

        ascii = b"ascii"
        ds.attrs["bytes"] = ascii
        ds.attrs["bytes_0dim"] = np.array(ascii, dtype=dt)
        ds.attrs["bytes_1dim"] = np.array([ascii], dtype=dt)
        ds.attrs["bytes_array"] = np.array([ascii, b"foobar"], dtype=dt)
        ds.attrs["bytes_list"] = [ascii]

        dt = h5py.string_dtype("utf-8", 10)
        # unicode needs to be encoded properly for fixed size string type
        ds.attrs["unicode_fixed"] = np.array(unicode.encode("utf-8"), dtype=dt)
        ds.attrs["unicode_fixed_0dim"] = np.array(unicode.encode("utf-8"), dtype=dt)
        if write_backend != "h5pyd":
            ds.attrs["unicode_fixed_1dim"] = np.array(
                [unicode.encode("utf-8")], dtype=dt
            )
            ds.attrs["unicode_fixed_arrary"] = np.array(
                [unicode.encode("utf-8"), "foobár".encode()], dtype=dt
            )

        dt = h5py.string_dtype("ascii", 10)
        ascii = "ascii"
        ds.attrs["ascii_fixed"] = np.array(ascii, dtype=dt)
        ds.attrs["ascii_fixed_0dim"] = np.array(ascii, dtype=dt)
        ds.attrs["ascii_fixed_1dim"] = np.array([ascii], dtype=dt)
        ds.attrs["ascii_fixed_array"] = np.array([ascii, "foobar"], dtype=dt)

        ascii = b"ascii"
        ds.attrs["bytes_fixed"] = np.array(ascii, dtype=dt)
        ds.attrs["bytes_fixed_0dim"] = np.array(ascii, dtype=dt)
        ds.attrs["bytes_fixed_1dim"] = np.array([ascii], dtype=dt)
        ds.attrs["bytes_fixed_array"] = np.array([ascii, b"foobar"], dtype=dt)

        ds.attrs["int"] = 1
        ds.attrs["intlist"] = [1]
        ds.attrs["int_array"] = np.arange(10)
        ds.attrs["empty_list"] = []
        ds.attrs["empty_array"] = np.array([])

        ds.flush()
        ds.close()

    with h5netcdf.File(tmp_backend_netcdf, mode="r", backend=read_backend) as ds:
        assert ds._h5py.__name__ == read_backend

        assert ds.attrs["unicode"] == unicode
        assert ds.attrs["unicode_0dim"] == unicode
        assert ds.attrs["unicode_1dim"] == unicode
        assert ds.attrs["unicode_arrary"] == [unicode, "foobár"]
        assert ds.attrs["unicode_list"] == unicode

        # bytes and strings are received as strings for h5py3
        ascii = "ascii"
        foobar = "foobar"
        assert ds.attrs["ascii"] == ascii
        assert ds.attrs["ascii_0dim"] == ascii
        assert ds.attrs["ascii_1dim"] == ascii
        assert ds.attrs["ascii_array"] == [ascii, foobar]
        assert ds.attrs["ascii_list"] == "ascii"

        assert ds.attrs["bytes"] == ascii
        assert ds.attrs["bytes_0dim"] == ascii
        assert ds.attrs["bytes_1dim"] == ascii
        assert ds.attrs["bytes_array"] == [ascii, foobar]
        assert ds.attrs["bytes_list"] == "ascii"

        assert ds.attrs["unicode_fixed"] == unicode
        assert ds.attrs["unicode_fixed_0dim"] == unicode
        if read_backend != "h5pyd":
            # todo: this breaks for some reason with h5pyd
            # it looks like this is already written as ascii
            assert ds.attrs["unicode_fixed_1dim"] == unicode
            assert ds.attrs["unicode_fixed_arrary"] == [unicode, "foobár"]

        ascii = "ascii"
        assert ds.attrs["ascii_fixed"] == ascii
        assert ds.attrs["ascii_fixed_0dim"] == ascii
        assert ds.attrs["ascii_fixed_1dim"] == ascii
        assert ds.attrs["ascii_fixed_array"] == [ascii, foobar]

        assert ds.attrs["bytes_fixed"] == ascii
        assert ds.attrs["bytes_fixed_0dim"] == ascii
        assert ds.attrs["bytes_fixed_1dim"] == ascii
        assert ds.attrs["bytes_fixed_array"] == [ascii, foobar]

        assert ds.attrs["int"] == 1
        assert ds.attrs["intlist"] == 1
        np.testing.assert_equal(ds.attrs["int_array"], np.arange(10))
        np.testing.assert_equal(ds.attrs["empty_list"], np.array([]))
        np.testing.assert_equal(ds.attrs["empty_array"], np.array([]))

    with legacyapi.Dataset(tmp_backend_netcdf, mode="r", backend=read_backend) as ds:
        assert ds._h5py.__name__ == read_backend

        assert ds.unicode == unicode
        assert ds.unicode_0dim == unicode
        assert ds.unicode_1dim == unicode
        assert ds.unicode_arrary == [unicode, "foobár"]
        assert ds.unicode_list == unicode

        # bytes and strings are received as strings for h5py3
        ascii = "ascii"
        foobar = "foobar"
        assert ds.ascii == ascii
        assert ds.ascii_0dim == ascii
        assert ds.ascii_1dim == ascii
        assert ds.ascii_array == [ascii, foobar]
        assert ds.ascii_list == ascii

        assert ds.bytes == ascii
        assert ds.bytes_0dim == ascii
        assert ds.bytes_1dim == ascii
        assert ds.bytes_array == [ascii, foobar]
        assert ds.bytes_list == ascii

        assert ds.unicode_fixed == unicode
        assert ds.unicode_fixed_0dim == unicode
        if read_backend != "h5pyd":
            # todo: this breaks for some reason with h5pyd
            # it looks like this is already written as ascii
            assert ds.unicode_fixed_1dim == unicode
            assert ds.unicode_fixed_arrary == [unicode, "foobár"]

        ascii = "ascii"
        assert ds.ascii_fixed == ascii
        assert ds.ascii_fixed_0dim == ascii
        assert ds.ascii_fixed_1dim == ascii
        assert ds.ascii_fixed_array == [ascii, "foobar"]

        assert ds.bytes_fixed == ascii
        assert ds.bytes_fixed_0dim == ascii
        assert ds.bytes_fixed_1dim == ascii
        assert ds.bytes_fixed_array == [ascii, "foobar"]

        assert ds.int == 1
        assert ds.intlist == 1
        np.testing.assert_equal(ds.int_array, np.arange(10))
        np.testing.assert_equal(ds.attrs["empty_list"], np.array([]))
        np.testing.assert_equal(ds.attrs["empty_array"], np.array([]))

    if not tmp_backend_netcdf.startswith(remote_h5) and has_netCDF4:
        import netCDF4

        with netCDF4.Dataset(tmp_backend_netcdf, mode="r") as ds:
            assert ds.unicode == unicode
            assert ds.unicode_0dim == unicode
            assert ds.unicode_1dim == unicode
            assert ds.unicode_arrary == [unicode, "foobár"]
            assert ds.unicode_list == unicode

            ascii = "ascii"
            assert ds.ascii == ascii
            assert ds.ascii_0dim == ascii
            assert ds.ascii_1dim == ascii
            assert ds.ascii_array == [ascii, "foobar"]
            assert ds.ascii_list == ascii

            assert ds.bytes == ascii
            assert ds.bytes_0dim == ascii
            assert ds.bytes_1dim == ascii
            assert ds.bytes_array == [ascii, "foobar"]
            assert ds.bytes_list == ascii

            assert ds.unicode_fixed == unicode
            assert ds.unicode_fixed_0dim == unicode
            assert ds.unicode_fixed_1dim == unicode
            assert ds.unicode_fixed_arrary == [unicode, "foobár"]

            assert ds.ascii_fixed == ascii
            assert ds.ascii_fixed_0dim == ascii
            assert ds.ascii_fixed_1dim == ascii
            assert ds.ascii_fixed_array == [ascii, "foobar"]

            assert ds.bytes_fixed == ascii
            assert ds.bytes_fixed_0dim == ascii
            assert ds.bytes_fixed_1dim == ascii
            assert ds.bytes_fixed_array == [ascii, "foobar"]

            assert ds.int == 1
            assert ds.intlist == 1
            np.testing.assert_equal(ds.int_array, np.arange(10))
            np.testing.assert_equal(ds.empty_list, np.array([]))
            np.testing.assert_equal(ds.empty_array, np.array([]))


@requires_h5py_ge_3_7_0
def test_vlen_string_dataset_fillvalue(
    tmp_local_netcdf, decode_vlen_strings, local_backend
):
    # check _FillValue for VLEN string datasets
    import h5py

    # first with new API
    with h5netcdf.File(tmp_local_netcdf, "w") as ds:
        ds.dimensions = {"string": 10}
        dt0 = h5py.string_dtype()
        fill_value0 = "bár"
        ds.create_variable("x0", ("string",), dtype=dt0, fillvalue=fill_value0)
        dt1 = h5py.string_dtype("ascii")
        fill_value1 = "bar"
        ds.create_variable("x1", ("string",), dtype=dt1, fillvalue=fill_value1)

    # check, if new API can read them
    with h5netcdf.File(
        tmp_local_netcdf, "r", **decode_vlen_strings, backend=local_backend
    ) as ds:
        assert ds._h5py.__name__ == local_backend
        decode_vlen = (
            decode_vlen_strings["decode_vlen_strings"] or local_backend == "pyfive"
        )
        fvalue0 = fill_value0 if decode_vlen else fill_value0.encode("utf-8")
        fvalue1 = fill_value1 if decode_vlen else fill_value1.encode("utf-8")
        assert ds["x0"][0] == fvalue0
        assert ds["x0"].attrs["_FillValue"] == fill_value0
        assert ds["x1"][0] == fvalue1
        assert ds["x1"].attrs["_FillValue"] == fill_value1

    # check if legacyapi can read them
    with legacyapi.Dataset(tmp_local_netcdf, "r", backend=local_backend) as ds:
        assert ds._h5py.__name__ == local_backend
        assert ds["x0"][0] == fill_value0
        assert ds["x0"]._FillValue == fill_value0
        assert ds["x1"][0] == fill_value1
        assert ds["x1"]._FillValue == fill_value1

    if has_netCDF4:
        import netCDF4

        # check if netCDF4-python can read them
        with netCDF4.Dataset(tmp_local_netcdf, "r") as ds:
            assert ds["x0"][0] == fill_value0
            assert ds["x0"]._FillValue == fill_value0
            assert ds["x1"][0] == fill_value1
            assert ds["x1"]._FillValue == fill_value1

    # second with legacyapi
    with legacyapi.Dataset(tmp_local_netcdf, "w") as ds:
        ds.createDimension("string", 10)
        fill_value0 = "bár"
        ds.createVariable("x0", str, ("string",), fill_value=fill_value0)
        fill_value1 = "bar"
        ds.createVariable("x1", str, ("string",), fill_value=fill_value1)

    # check if new API can read them
    with h5netcdf.File(
        tmp_local_netcdf, "r", **decode_vlen_strings, backend=local_backend
    ) as ds:
        assert ds._h5py.__name__ == local_backend
        decode_vlen = (
            decode_vlen_strings["decode_vlen_strings"] or local_backend == "pyfive"
        )
        fvalue0 = fill_value0 if decode_vlen else fill_value0.encode("utf-8")
        fvalue1 = fill_value1 if decode_vlen else fill_value1.encode("utf-8")
        assert ds["x0"][0] == fvalue0
        assert ds["x0"].attrs["_FillValue"] == fill_value0
        assert ds["x1"][0] == fvalue1
        assert ds["x1"].attrs["_FillValue"] == fill_value1

    # check if legacyapi can read them
    with legacyapi.Dataset(tmp_local_netcdf, "r", backend=local_backend) as ds:
        assert ds._h5py.__name__ == local_backend
        assert ds["x0"][0] == fill_value0
        assert ds["x0"]._FillValue == fill_value0
        assert ds["x1"][0] == fill_value1
        assert ds["x1"]._FillValue == fill_value1

    if has_netCDF4:
        import netCDF4

        # check if netCDF4-python can read them
        with netCDF4.Dataset(tmp_local_netcdf, "r") as ds:
            assert ds["x0"][0] == fill_value0
            assert ds["x0"]._FillValue == fill_value0
            assert ds["x1"][0] == fill_value1
            assert ds["x1"]._FillValue == fill_value1


@requires_h5py_ros3
def test_ros3():
    import h5py

    kwargs = (
        {}
        if h5py.version.hdf5_version_tuple < (2, 0, 0)
        else {"aws_region": b"us-east-2"}
    )
    fname = "https://dandiarchive.s3.amazonaws.com/ros3test.hdf5"
    try:
        req = urllib.request.Request(fname, method="HEAD")
        with urllib.request.urlopen(req, timeout=3) as resp:
            if resp.status >= 400:
                pytest.skip(f"Skipping test: URL returned {resp.status}")
    except Exception as e:
        pytest.skip(f"Skipping ros3 test: cannot read remote file ({e})")
    else:
        with h5netcdf.File(fname, "r", driver="ros3", **kwargs) as f:
            assert "mydataset" in list(f)


def test_user_type_errors_new_api(tmp_local_or_remote_netcdf):
    enum_dict1 = dict(one=1, two=2, three=3, missing=254)
    enum_dict2 = dict(one=0, two=2, three=3, missing=255)
    with h5netcdf.File("test.nc", "w") as ds0:
        enum_type_ext = ds0.create_enumtype(np.uint8, "enum_t", enum_dict1)
        with h5netcdf.File(tmp_local_or_remote_netcdf, "w") as ds:
            ds.dimensions = {"enum_dim": 4}
            g = ds.create_group("subgroup")
            enum_type = ds.create_enumtype(np.uint8, "enum_t", enum_dict1)

            if tmp_local_or_remote_netcdf.startswith(remote_h5):
                testcontext = raises(OSError, match="name already exists")
            else:
                testcontext = raises((KeyError, TypeError), match="name already exists")
            with testcontext:
                ds.create_enumtype(np.uint8, "enum_t", enum_dict2)

            enum_type2 = g.create_enumtype(np.uint8, "enum_t2", enum_dict2)
            g.create_enumtype(np.uint8, "enum_t", enum_dict2)
            with raises(TypeError, match="Please provide h5netcdf user type"):
                ds.create_variable(
                    "enum_var1",
                    ("enum_dim",),
                    dtype=enum_type._h5ds,
                    fillvalue=enum_dict1["missing"],
                )
            with raises(TypeError, match="is not committed into current file"):
                ds.create_variable(
                    "enum_var2",
                    ("enum_dim",),
                    dtype=enum_type_ext,
                    fillvalue=enum_dict1["missing"],
                )
            with raises(TypeError, match="is not accessible in current group"):
                ds.create_variable(
                    "enum_var3",
                    ("enum_dim",),
                    dtype=enum_type2,
                    fillvalue=enum_dict2["missing"],
                )
            with raises(TypeError, match="Another dtype with same name"):
                g.create_variable(
                    "enum_var4",
                    ("enum_dim",),
                    dtype=enum_type,
                    fillvalue=enum_dict2["missing"],
                )


def test_user_type_errors_legacyapi(tmp_local_or_remote_netcdf):
    enum_dict1 = dict(one=1, two=2, three=3, missing=254)
    enum_dict2 = dict(one=0, two=2, three=3, missing=255)
    with legacyapi.Dataset("test.nc", "w") as ds0:
        enum_type_ext = ds0.createEnumType(np.uint8, "enum_t", enum_dict1)
        with legacyapi.Dataset(tmp_local_or_remote_netcdf, "w") as ds:
            ds.createDimension("enum_dim", 4)
            g = ds.createGroup("subgroup")
            enum_type = ds.createEnumType(np.uint8, "enum_t", enum_dict1)
            if tmp_local_or_remote_netcdf.startswith(remote_h5):
                testcontext = raises(OSError, match="name already exists")
            else:
                testcontext = raises((KeyError, TypeError), match="name already exists")
            with testcontext:
                ds.createEnumType(np.uint8, "enum_t", enum_dict1)

            enum_type2 = g.createEnumType(np.uint8, "enum_t2", enum_dict2)
            g.create_enumtype(np.uint8, "enum_t", enum_dict2)
            with raises(TypeError, match="Please provide h5netcdf user type"):
                ds.createVariable(
                    "enum_var1",
                    enum_type._h5ds,
                    ("enum_dim",),
                    fill_value=enum_dict1["missing"],
                )
            with raises(TypeError, match="is not committed into current file"):
                ds.createVariable(
                    "enum_var2",
                    enum_type_ext,
                    ("enum_dim",),
                    fill_value=enum_dict1["missing"],
                )
            with raises(TypeError, match="is not accessible in current group"):
                ds.createVariable(
                    "enum_var3",
                    enum_type2,
                    ("enum_dim",),
                    fill_value=enum_dict2["missing"],
                )
            with raises(TypeError, match="Another dtype with same name"):
                g.createVariable(
                    "enum_var4",
                    enum_type,
                    ("enum_dim",),
                    fill_value=enum_dict2["missing"],
                )


def test_enum_type_errors_new_api(tmp_local_or_remote_netcdf):
    enum_dict1 = dict(one=1, two=2, three=3, missing=254)
    enum_dict2 = dict(one=0, two=2, three=3, missing=255)
    with h5netcdf.File(tmp_local_or_remote_netcdf, "w") as ds:
        ds.dimensions = {"enum_dim": 4}
        enum_type = ds.create_enumtype(np.uint8, "enum_t", enum_dict1)
        enum_type2 = ds.create_enumtype(np.uint8, "enum_t2", enum_dict2)

        # 1.
        with warns(UserWarning, match="default fill_value 0 which IS defined"):
            ds.create_variable(
                "enum_var1",
                ("enum_dim",),
                dtype=enum_type2,
            )
        # 2. is for legacyapi only
        # 3.
        with warns(UserWarning, match="default fill_value 0 which IS NOT defined"):
            ds.create_variable(
                "enum_var2",
                ("enum_dim",),
                dtype=enum_type,
            )
        # 4.
        with warns(UserWarning, match="with specified fill_value 0 which IS NOT"):
            ds.create_variable(
                "enum_var3",
                ("enum_dim",),
                dtype=enum_type,
                fillvalue=0,
            )
        # 5.
        with raises(ValueError, match="with specified fill_value 100 which IS NOT"):
            ds.create_variable(
                "enum_var4",
                ("enum_dim",),
                dtype=enum_type,
                fillvalue=100,
            )


def test_enum_type_errors_legacyapi(tmp_local_or_remote_netcdf):
    enum_dict1 = dict(one=1, two=2, three=3, missing=254)
    enum_dict2 = dict(one=0, two=2, three=3, missing=255)
    with legacyapi.Dataset(tmp_local_or_remote_netcdf, "w") as ds:
        ds.createDimension("enum_dim", 4)
        enum_type = ds.createEnumType(np.uint8, "enum_t", enum_dict1)
        enum_type2 = ds.createEnumType(np.uint8, "enum_t2", enum_dict2)

        # 1.
        with warns(UserWarning, match="default fill_value 255 which IS defined"):
            ds.createVariable(
                "enum_var1",
                enum_type2,
                ("enum_dim",),
            )
        # 2.
        with raises(ValueError, match="default fill_value 255 which IS NOT"):
            ds.createVariable(
                "enum_var2",
                enum_type,
                ("enum_dim",),
            )
        # 3. is only for new api
        # 4.
        with warns(UserWarning, match="interpreted as '_UNDEFINED' by netcdf-c."):
            ds.createVariable(
                "enum_var3",
                enum_type,
                ("enum_dim",),
                fill_value=0,
            )
        # 5.
        with raises(ValueError, match="with specified fill_value 100 which IS NOT"):
            ds.createVariable("enum_var4", enum_type, ("enum_dim",), fill_value=100)


def test_enum_type(write_backend, read_backend, tmp_backend_netcdf):
    # test EnumType
    enum_dict = dict(one=1, two=2, three=3, missing=255)
    enum_dict2 = dict(one=1, two=2, three=3, missing=254)
    # first with new API
    with h5netcdf.File(tmp_backend_netcdf, "w", backend=write_backend) as ds:
        ds.dimensions = {"enum_dim": 4}
        ds.create_enumtype(np.uint8, "enum_t2", enum_dict2)
        enum_type = ds.create_enumtype(np.uint8, "enum_t", enum_dict)
        v = ds.create_variable(
            "enum_var", ("enum_dim",), dtype=enum_type, fillvalue=enum_dict["missing"]
        )
        v[0:3] = [1, 2, 3]
        with raises(ValueError, match="assign illegal value"):
            v[3] = 5

    # check, if new API can read them
    with h5netcdf.File(tmp_backend_netcdf, "r", backend=read_backend) as ds:
        enum_type = ds.enumtypes["enum_t"]
        enum_var = ds["enum_var"]
        assert enum_type.enum_dict == enum_dict
        assert array_equal(enum_var, np.ma.masked_equal([1, 2, 3, 255], 255))
        assert enum_var.attrs["_FillValue"] == 255
        assert enum_var.datatype == enum_type
        assert enum_var.datatype.name == "enum_t"

    # check if legacyapi can read them
    with legacyapi.Dataset(tmp_backend_netcdf, "r", backend=read_backend) as ds:
        enum_type = ds.enumtypes["enum_t"]
        enum_var = ds["enum_var"]
        assert enum_type.enum_dict == enum_dict
        assert array_equal(enum_var, np.ma.masked_equal([1, 2, 3, 255], 255))
        assert enum_var.attrs["_FillValue"] == 255
        assert enum_var.datatype == enum_type
        assert enum_var.datatype.name == "enum_t"

    if not tmp_backend_netcdf.startswith(remote_h5) and has_netCDF4:
        import netCDF4

        # check if netCDF4-python can read them
        with netCDF4.Dataset(tmp_backend_netcdf, "r") as ds:
            enum_type = ds.enumtypes["enum_t"]
            enum_var = ds["enum_var"]
            assert enum_type.enum_dict == enum_dict
            assert array_equal(enum_var, np.ma.masked_equal([1, 2, 3, 255], 255))
            assert enum_var._FillValue == 255
            assert repr(enum_var.datatype) == repr(enum_type)
            assert enum_var.datatype.name == "enum_t"

    # second with legacyapi
    with legacyapi.Dataset(tmp_backend_netcdf, "w", backend=write_backend) as ds:
        ds.createDimension("enum_dim", 4)
        enum_type = ds.createEnumType(np.uint8, "enum_t", enum_dict)
        v = ds.createVariable(
            "enum_var", enum_type, ("enum_dim",), fill_value=enum_dict["missing"]
        )
        v[0:3] = [1, 2, 3]
        with raises(ValueError, match="assign illegal value"):
            v[3] = 5

    # check, if new API can read them
    with h5netcdf.File(tmp_backend_netcdf, "r", backend=read_backend) as ds:
        enum_type = ds.enumtypes["enum_t"]
        enum_var = ds["enum_var"]
        assert enum_type.enum_dict == enum_dict
        assert array_equal(enum_var, np.ma.masked_equal([1, 2, 3, 255], 255))
        assert enum_var.attrs["_FillValue"] == 255
        assert enum_var.datatype == enum_type
        assert enum_var.datatype.name == "enum_t"

    # check if legacyapi can read them
    with legacyapi.Dataset(tmp_backend_netcdf, "r", backend=read_backend) as ds:
        enum_type = ds.enumtypes["enum_t"]
        enum_var = ds["enum_var"]
        assert enum_type.enum_dict == enum_dict
        assert array_equal(enum_var, np.ma.masked_equal([1, 2, 3, 255], 255))
        assert enum_var.attrs["_FillValue"] == 255
        assert enum_var.datatype == enum_type
        assert enum_var.datatype.name == "enum_t"

    if not tmp_backend_netcdf.startswith(remote_h5) and has_netCDF4:
        # check if netCDF4-python can read them
        import netCDF4

        with netCDF4.Dataset(tmp_backend_netcdf, "r") as ds:
            enum_type = ds.enumtypes["enum_t"]
            enum_var = ds["enum_var"]
            assert enum_type.enum_dict == enum_dict
            assert array_equal(enum_var, np.ma.masked_equal([1, 2, 3, 255], 255))
            assert enum_var._FillValue == 255
            assert repr(enum_var.datatype) == repr(enum_type)
            assert enum_var.datatype.name == "enum_t"

    if not tmp_backend_netcdf.startswith(remote_h5) and has_netCDF4:
        # third with netCDF4 api
        import netCDF4

        with netCDF4.Dataset(tmp_backend_netcdf, "w") as ds:
            ds.createDimension("enum_dim", 4)
            enum_type = ds.createEnumType(np.uint8, "enum_t", enum_dict)
            v = ds.createVariable(
                "enum_var", enum_type, ("enum_dim",), fill_value=enum_dict["missing"]
            )
            v[0:3] = [1, 2, 3]
            with raises(ValueError, match="assign illegal value to Enum variable"):
                v[3] = 5

        # check, if new API can read them
        with h5netcdf.File(tmp_backend_netcdf, "r", backend=read_backend) as ds:
            enum_type = ds.enumtypes["enum_t"]
            enum_var = ds["enum_var"]
            assert enum_type.enum_dict == enum_dict
            assert array_equal(enum_var, np.ma.masked_equal([1, 2, 3, 255], 255))
            assert enum_var.attrs["_FillValue"] == 255
            assert enum_var.datatype == enum_type
            assert enum_var.datatype.name == "enum_t"

        # check if legacyapi can read them
        with legacyapi.Dataset(tmp_backend_netcdf, "r", backend=read_backend) as ds:
            enum_type = ds.enumtypes["enum_t"]
            enum_var = ds["enum_var"]
            assert enum_type.enum_dict == enum_dict
            assert array_equal(enum_var, np.ma.masked_equal([1, 2, 3, 255], 255))
            assert enum_var.attrs["_FillValue"] == 255
            assert enum_var.datatype == enum_type
            assert enum_var.datatype.name == "enum_t"

        # check if netCDF4-python can read them
        with netCDF4.Dataset(tmp_backend_netcdf, "r") as ds:
            enum_type = ds.enumtypes["enum_t"]
            enum_var = ds["enum_var"]
            assert enum_type.enum_dict == enum_dict
            assert array_equal(enum_var, np.ma.masked_equal([1, 2, 3, 255], 255))
            assert enum_var._FillValue == 255
            assert repr(enum_var.datatype) == repr(enum_type)
            assert enum_var.datatype.name == "enum_t"


@pytest.mark.parametrize("dtype", ["int", "int8", "uint16", "float32", "int64"])
def test_vltype_creation(
    write_backend, read_backend, tmp_backend_netcdf, netcdf_write_module, dtype
):
    # skip for netCDF4 writer for remote hsds files
    if netcdf_write_module.__name__ == "netCDF4" and tmp_backend_netcdf.startswith(
        remote_h5
    ):
        pytest.skip("netCDF4 not working with h5pyd")

    with netcdf_write_module.Dataset(tmp_backend_netcdf, "w") as ds:
        ds.createVLType(dtype, "vlen_t")

    with h5netcdf.File(tmp_backend_netcdf, "r", backend=read_backend) as ds:
        vlen_type = ds.vltypes["vlen_t"]
        assert isinstance(vlen_type, VLType)
        # todo: fix upstream, no check_vlen_dtype function
        if read_backend != "pyfive":
            assert ds._h5py.check_vlen_dtype(vlen_type.dtype) == np.dtype(dtype)
        assert vlen_type.name == "vlen_t"

    with legacyapi.Dataset(tmp_backend_netcdf, "r", backend=read_backend) as ds:
        vlen_type = ds.vltypes["vlen_t"]
        assert isinstance(vlen_type, legacyapi.VLType)
        # todo: fix upstream, no check_vlen_dtype function
        if read_backend != "pyfive":
            assert ds._h5py.check_vlen_dtype(vlen_type.dtype) == np.dtype(dtype)
        assert vlen_type.name == "vlen_t"

    if not tmp_backend_netcdf.startswith(remote_h5) and has_netCDF4:
        import netCDF4

        with netCDF4.Dataset(tmp_backend_netcdf, "r") as ds:
            vlen_type = ds.vltypes["vlen_t"]
            assert isinstance(vlen_type, netCDF4.VLType)
            assert vlen_type.dtype == np.dtype(dtype)
            assert vlen_type.name == "vlen_t"


@requires_netCDF4
def test_compoundtype_creation(tmp_local_or_remote_netcdf, netcdf_write_module):
    # compound type is created with array of chars
    compound = np.dtype(
        [
            ("time", np.int32),
            ("station_name", "S1", 10),
            ("temperature", np.float32),
            ("pressure", np.float32),
        ]
    )

    # data is filled with fixed strings
    compound2 = np.dtype(
        [
            ("time", np.int32),
            ("station_name", "S10"),
            ("temperature", np.float32),
            ("pressure", np.float32),
        ]
    )
    cmp_array = np.array(
        [
            (0, *["Boulder"], 0.0, 0.0),
            (1, *["New York"], 2.0, 3.0),
            (2, *["Denver"], 4.0, 6.0),
            (3, *["Washington"], 5.0, 7.0),
            (4, *["Wachtberg"], 6.0, 8.0),
        ],
        dtype=compound2,
    )
    if (
        netcdf_write_module.__name__ == "netCDF4"
        and tmp_local_or_remote_netcdf.startswith(remote_h5)
    ):
        pytest.skip("does not work for netCDF4")
    with netcdf_write_module.Dataset(tmp_local_or_remote_netcdf, "w") as ds:
        ds.createDimension("x", 5)
        ds.createGroup("test")
        compound_t = ds.createCompoundType(compound, "cmp_t")
        var = ds.createVariable("data", compound_t, ("x",))
        var[:] = cmp_array

    if not tmp_local_or_remote_netcdf.startswith(remote_h5):
        import netCDF4

        with netCDF4.Dataset(tmp_local_or_remote_netcdf, "r") as ds:
            cmptype = ds.cmptypes["cmp_t"]
            assert isinstance(cmptype, netCDF4.CompoundType)
            assert cmptype.name == "cmp_t"
            assert array_equal(ds["data"][:], cmp_array)
            assert ds["data"].datatype == cmptype.dtype

    with legacyapi.Dataset(tmp_local_or_remote_netcdf, "r") as ds:
        cmptype = ds.cmptypes["cmp_t"]
        assert isinstance(cmptype, h5netcdf.legacyapi.CompoundType)
        assert cmptype.name == "cmp_t"
        assert array_equal(ds["data"][:], cmp_array)
        assert ds["data"].datatype == cmptype
        assert ds["data"].dtype == cmptype.dtype


@requires_netCDF4_ge_1_7_0
def test_nc_complex_compatibility(tmp_local_or_remote_netcdf, netcdf_write_module):
    if tmp_local_or_remote_netcdf.startswith(remote_h5):
        pytest.skip("not yet implemented in h5pyd/hsds")
    # native complex
    complex_array = np.array([0 + 0j, 1 + 0j, 0 + 1j, 1 + 1j, 0.25 + 0.75j])
    # compound complex
    complex128 = np.dtype(
        {
            "names": ["r", "i"],
            "formats": ["f8", "f8"],
            "offsets": [0, 8],
            "itemsize": 16,
            "aligned": True,
        }
    )
    cdata = np.array(
        [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0), (0.25, 0.75)], dtype=complex128
    )
    kwargs = {}
    if (
        netcdf_write_module.__name__ == "netCDF4"
        and tmp_local_or_remote_netcdf.startswith(remote_h5)
    ):
        pytest.skip("does not work for netCDF4")

    if netcdf_write_module.__name__ == "netCDF4":
        kwargs.update(auto_complex=True)
    with netcdf_write_module.Dataset(tmp_local_or_remote_netcdf, "w", **kwargs) as ds:
        ds.createDimension("x", size=len(complex_array))
        var = ds.createVariable("data", "c16", ("x",))
        var[:] = complex_array

    with legacyapi.Dataset(tmp_local_or_remote_netcdf, "r") as ds:
        dtype = ds.cmptypes["_PFNC_DOUBLE_COMPLEX_TYPE"]
        assert isinstance(dtype, h5netcdf.legacyapi.CompoundType)
        assert dtype.name == "_PFNC_DOUBLE_COMPLEX_TYPE"
        assert array_equal(ds["data"][:], complex_array)

    if not tmp_local_or_remote_netcdf.startswith(remote_h5):
        import netCDF4

        with netCDF4.Dataset(tmp_local_or_remote_netcdf, "r", auto_complex=True) as ds:
            dtype = ds.cmptypes["_PFNC_DOUBLE_COMPLEX_TYPE"]
            assert isinstance(dtype, netCDF4._netCDF4.CompoundType)
            assert array_equal(ds["data"][:], complex_array)

        with netCDF4.Dataset(tmp_local_or_remote_netcdf, "r", auto_complex=False) as ds:
            dtype = ds.cmptypes["_PFNC_DOUBLE_COMPLEX_TYPE"]
            assert isinstance(dtype, netCDF4._netCDF4.CompoundType)
            assert array_equal(ds["data"][:], cdata)


@requires_netCDF4_ge_1_7_0
def test_complex_type_creation_errors(tmp_local_netcdf):
    complex_array = np.array([0 + 0j, 1 + 0j, 0 + 1j, 1 + 1j, 0.25 + 0.75j])

    with legacyapi.Dataset(tmp_local_netcdf, "w") as ds:
        ds.createDimension("x", size=len(complex_array))
        with raises(TypeError, match="data type 'c4' not understood"):
            ds.createVariable("data", "c4", ("x",))

    if "complex256" not in np.sctypeDict:
        pytest.skip("numpy 'complex256' dtype not available")
    with legacyapi.Dataset(tmp_local_netcdf, "w") as ds:
        ds.createDimension("x", size=len(complex_array))
        with raises(
            TypeError,
            match="Currently only 'complex64' and 'complex128' dtypes are allowed.",
        ):
            ds.createVariable("data", "c32", ("x",))


@requires_h5pyd
def test_hsds(hsds_up):
    # test hsds setup/write
    if not hsds_up:
        pytest.skip("HSDS service not running")
    rnd = "".join(random.choice(string.ascii_uppercase) for _ in range(5))
    fname = f"hdf5://testfile{rnd}.nc"
    with h5netcdf.File(fname, "w") as ds:
        g = ds.create_group("test")
        g.dimensions["x"] = None
        g.create_variable("var1", ("x",), dtype="i8")

    with h5netcdf.File(fname, "r") as ds:
        print(ds["test"]["var1"])


@requires_h5pyd
def test_h5pyd_driver(hsds_up):
    # test that specifying driver='h5pyd' forces use of h5pyd
    # only in case of remote path
    import h5pyd

    if not hsds_up:
        pytest.skip("HSDS service not running")
    rnd = "".join(random.choice(string.ascii_uppercase) for _ in range(5))
    fname = f"hdf5://testfile{rnd}.nc"
    with h5netcdf.File(fname, "w", backend="h5pyd") as ds:
        assert ds._h5py == h5pyd
        assert isinstance(ds._h5file, h5pyd.File)

    fname = f"/testfile{rnd}.nc"
    with h5netcdf.File(fname, "w", backend="h5pyd") as ds:
        assert ds._h5py == h5pyd
        assert isinstance(ds._h5file, h5pyd.File)


@requires_h5pyd
def test_h5pyd_nonchunked_scalars(hsds_up):
    import h5pyd

    if not hsds_up:
        pytest.skip("HSDS service not running")
    rnd = "".join(random.choice(string.ascii_uppercase) for _ in range(5))
    fname = f"hdf5://testfile{rnd}.nc"
    with h5pyd.File(fname, "w") as ds:
        ds.create_dataset("foo", data=b"1234")
    with h5netcdf.File(fname, "r", backend="h5pyd") as ds:
        # h5pyd does not expose HSDS's internal chunking for scalar datasets
        assert ds["foo"]._h5ds.chunks is None
        assert ds["foo"].chunks is None


@requires_h5pyd
def test_h5pyd_append(tmp_remote_netcdf):
    with h5netcdf.File(tmp_remote_netcdf, "a", backend="h5pyd") as ds:
        assert ds._preexisting_file

    with h5netcdf.File(tmp_remote_netcdf, "a", backend="h5pyd") as ds:
        assert ds._preexisting_file


@requires_h5py
def test_raise_on_closed_file(tmp_local_netcdf):
    f = h5netcdf.File(tmp_local_netcdf, "w")
    f.dimensions = {"x": 5}
    v = f.create_variable("hello", ("x",), float)
    v[:] = np.ones(5)
    f.close()
    with raises(
        ValueError,
        match=f"I/O operation on <Closed h5netcdf.File>: '{tmp_local_netcdf}'",
    ):
        print(v[:])


def write_legacy_string_array(tmp_netcdf, write_module, format):
    ds = write_module.Dataset(tmp_netcdf, mode="w", format=format)

    # we do not handle "_Encoding"
    if write_module.__name__ == "netCDF4":
        ds.set_auto_chartostring(False)

    data = np.array(
        [
            [b"apple ", b"berry ", b"cherry", b"dates ", b"elder "],
            [b"fig   ", b"grape ", b"honey ", b"iris  ", b"jelly "],
            [b"kiwi  ", b"lemon ", b"mango ", b"nectar", b"olive "],
            [b"peach ", b"quince", b"raisin", b"salak ", b"tomat "],
        ],
        dtype="S6",
    )

    data = string_to_char(data)

    ds.createDimension("n1", None)
    ds.createDimension("n2", 5)
    ds.createDimension("nchar", 6)

    v = ds.createVariable("strings", "S1", ("n1", "n2", "nchar"))

    # netCDF4 can't resize with incomplete slices and unfitting dimensions
    if write_module.__name__ == "netCDF4":
        v[...] = data

    v[:-1] = data[:-1]
    v[-1] = data[-1]
    v[-1, -1] = data[-1, -1]
    ds.close()


@pytest.mark.parametrize("strict", [True, False])
@pytest.mark.xfail(reason="STRPAD differences between netcdf4/h5netcdf")
def test_dump_string_array(tmp_local_netcdf, h5dump, data_model, strict):
    import netCDF4

    write_legacy_string_array(tmp_local_netcdf, netCDF4, **data_model)
    expected = h5dump(tmp_local_netcdf, strict=strict)

    write_legacy_string_array(tmp_local_netcdf, legacyapi, **data_model)
    actual = h5dump(tmp_local_netcdf, strict=strict)

    assert actual == expected


def maybe_resize_with_broadcasting(tmp_netcdf, write_module, data_model):
    ds = write_module.Dataset(tmp_netcdf, mode="w", **data_model)
    n1, n2, n3 = 4, 5, 6
    data = np.arange(n1 * n2 * n3).reshape((n1, n2, n3))

    ds.createDimension("n1", None)
    ds.createDimension("n2", n2)
    ds.createDimension("n3", n3)

    v = ds.createVariable("numbers", "i4", ("n1", "n2", "n3"))
    # netcdf4-python does not handle this, need to write once with full data
    if write_module.__name__ == "netCDF4":
        v[:] = data
    v[:-1] = data[:-1]
    v[-1] = data[-1]
    v[-1, -1] = data[-1, -1]
    ds.close()


@pytest.mark.parametrize("dataset", [None, "numbers"])
@pytest.mark.parametrize("strict", [True, False])
@pytest.mark.xfail(
    reason="REFERENCE_LIST: differences in compound type between netcdf4/h5netcdf"
)
def test_dump_maybe_resize_with_broadcasting(
    tmp_local_netcdf, data_model, h5dump, dataset, strict
):
    import netCDF4

    maybe_resize_with_broadcasting(tmp_local_netcdf, netCDF4, data_model)
    expected = h5dump(tmp_local_netcdf, strict=strict, dataset=dataset)

    maybe_resize_with_broadcasting(tmp_local_netcdf, legacyapi, data_model)
    actual = h5dump(tmp_local_netcdf, strict=strict, dataset=dataset)

    assert actual == expected


def test_is_classic(tmp_local_netcdf):
    """Check that the generated file is recognized as netCDF-4 classic model by ncdump."""
    import subprocess

    write_h5netcdf(tmp_local_netcdf, format="NETCDF4_CLASSIC")

    out = subprocess.run(["ncdump", "-k", tmp_local_netcdf], capture_output=True)
    assert out.stdout.decode().strip() == "netCDF-4 classic model"


def test_filters(tmp_local_netcdf):
    write_h5netcdf(tmp_local_netcdf)
    with h5netcdf.File(tmp_local_netcdf, "r") as ds:
        assert ds["foo"].compression == "gzip"
        assert ds["foo"].filters()["zlib"]
        # This variable is present in netcdf4 so we want to make sure it is also here
        assert not ds["foo"].filters()["zstd"]
        h5netcdf_filters = ds["foo"].filters()

    if has_netCDF4:
        import netCDF4

        with netCDF4.Dataset(tmp_local_netcdf, "r") as ds:
            netcdf4_filters = ds["foo"].filters()
        # to be compliant with old netcdf4-python, we only test keys
        # available in netcdf4_filters
        missing = netcdf4_filters.items() - h5netcdf_filters.items()
        assert not missing, f"Missing or mismatched filters: {missing}"


@pytest.mark.parametrize(
    "attr", [("un", "deux"), ["un", "deux"], ("one", "two"), ["one", "two"]]
)
def test_attributes_list(tmp_local_netcdf, attr):
    # regression test for https://github.com/h5netcdf/h5netcdf/issues/291
    with h5netcdf.File(tmp_local_netcdf, mode="w") as hf:
        hf.attrs["foo"] = attr

    with h5netcdf.File(tmp_local_netcdf, mode="r") as hf:
        assert hf.attrs["foo"][0] == attr[0]
        assert hf.attrs["foo"][1] == attr[1]
        assert isinstance(hf.attrs["foo"], list)


def test_group_dimensions(tmp_local_netcdf):
    # regression test for https://github.com/h5netcdf/h5netcdf/issues/293
    with h5netcdf.File(tmp_local_netcdf, mode="w") as f:
        group = f.create_group("data")
        dims = {"y": 3, "x": 3, "z": None, "z1": None}
        group.dimensions = dims
        assert list(group.dimensions) == ["y", "x", "z", "z1"]
        group.dimensions["z2"] = None
        assert list(group.dimensions) == ["y", "x", "z", "z1", "z2"]


def test_group_dimensions_classic(tmp_local_netcdf):
    # regression test for https://github.com/h5netcdf/h5netcdf/issues/293
    with h5netcdf.File(tmp_local_netcdf, mode="w", format="NETCDF4_CLASSIC") as f:
        group = f.create_group("data")
        dims = {"y": 3, "x": 3, "z": None, "z1": None}
        with raises(CompatibilityError, match=r"Only one unlimited dimension allowed"):
            group.dimensions = dims
        assert list(group.dimensions) == []
        dims = {"y": 3, "x": 3, "z": None}
        group.dimensions = dims
        assert list(group.dimensions) == ["y", "x", "z"]
        with raises(CompatibilityError, match=r"Only one unlimited dimension allowed"):
            group.dimensions["z1"] = None
        assert list(group.dimensions) == ["y", "x", "z"]


@requires_h5py
@requires_netCDF4
@pytest.mark.parametrize("value", ["", b"", np.array([], dtype="S1")])
def test_empty_string_attribute_classic(tmp_local_netcdf, value):
    import h5py
    import netCDF4

    with h5netcdf.File(tmp_local_netcdf, mode="w", format="NETCDF4_CLASSIC") as f:
        f.attrs["empty"] = value
        f.dimensions = {"x": 1}
        v = f.create_variable("v", ("x",), "f4")
        v.attrs["empty"] = value

    with h5netcdf.File(tmp_local_netcdf, "r") as f:
        assert f.attrs["empty"] == b""
        assert f["v"].attrs["empty"] == b""
        # same layout as netCDF-C: scalar, size-1, null-terminated string
        attr = f.attrs._h5attrs.get_id("empty")
        assert attr.get_type().get_size() == 1
        assert attr.get_type().get_strpad() == h5py.h5t.STR_NULLTERM
        assert attr.get_space().get_simple_extent_type() == h5py.h5s.SCALAR

    with netCDF4.Dataset(tmp_local_netcdf, "r") as ds:
        assert ds.getncattr("empty") == ""
        assert ds["v"].getncattr("empty") == ""


@requires_h5py
@requires_netCDF4
def test_empty_string_attribute_classic_write_module(
    tmp_local_netcdf, netcdf_write_module
):
    import h5py
    import netCDF4

    with netcdf_write_module.Dataset(
        tmp_local_netcdf, "w", format="NETCDF4_CLASSIC"
    ) as ds:
        ds.setncattr("empty", "")
        ds.createDimension("x", 1)
        v = ds.createVariable("v", "f4", ("x",))
        v.setncattr("empty", "")

    with h5netcdf.File(tmp_local_netcdf, "r") as f:
        assert f.attrs["empty"] == b""
        assert f["v"].attrs["empty"] == b""
        # netCDF4 and h5netcdf.legacyapi write the same layout
        attr = f.attrs._h5attrs.get_id("empty")
        assert attr.get_type().get_size() == 1
        assert attr.get_type().get_strpad() == h5py.h5t.STR_NULLTERM
        assert attr.get_space().get_simple_extent_type() == h5py.h5s.SCALAR

    with netCDF4.Dataset(tmp_local_netcdf, "r") as ds:
        assert ds.getncattr("empty") == ""
        assert ds["v"].getncattr("empty") == ""
