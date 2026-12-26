# For details on how netCDF4 builds on HDF5:
# https://docs.unidata.ucar.edu/netcdf-c/current/file_format_specifications.html#netcdf_4_spec
import operator
import os
import warnings
import weakref
from collections import ChainMap, Counter, OrderedDict, defaultdict
from collections.abc import Mapping

import numpy as np
from packaging import version

from . import __version__
from .attrs import Attributes
from .dimensions import Dimension, Dimensions, _check_classic_unlimited
from .utils import (
    CompatibilityError,
    Frozen,
    _commit_enum_type,
    _create_classic_string_dataset,
    _create_enum_dataset,
    _create_enum_dataset_attribute,
    _create_string_attribute,
    _readonly_cached_property,
)

try:
    import h5py  # noqa
except ImportError:
    no_h5py = True
else:
    no_h5py = False

try:
    import h5pyd  # noqa
except ImportError:
    no_h5pyd = True
else:
    no_h5pyd = False

try:
    import pyfive  # noqa
except ImportError:
    no_pyfive = True
else:
    no_pyfive = False


NOT_A_VARIABLE = b"This is a netCDF dimension but not a netCDF variable."


def _join_h5paths(parent_path, child_path):
    return "/".join([parent_path.rstrip("/"), child_path.lstrip("/")])


def _name_from_dimension(dim):
    # First value in a dimension is the actual dimension scale
    # which we'll use to extract the name.
    return dim[0].name.split("/")[-1]


def _invalid_netcdf_feature(feature, allow):
    if not allow:
        msg = (
            f"{feature} are not a supported NetCDF feature, and are not allowed by "
            "h5netcdf unless invalid_netcdf=True."
        )
        raise CompatibilityError(msg)


def _transform_1d_boolean_indexers(key):
    """Find and transform 1D boolean indexers to int"""
    # Convert 1D boolean arrays/lists to integer indices,
    # leaving all other types unchanged
    return tuple(
        np.flatnonzero(arr) if arr.dtype == bool else k
        for k in key
        for arr in [np.asanyarray(k)]
    )


def _expand_ellipsis(key, ndim):
    """Expand key to a tuple with one indexer per dimension, keeping integers."""
    # ToDo: restructure this routine to gain more performance
    # short circuit, if we have only slice
    if key is tuple and all(isinstance(k, slice) for k in key):
        return key

    # always return tuple and force colons to slices
    key = np.index_exp[key]

    # dimensions
    len_key = len(key)

    # find Ellipsis
    ellipsis = [i for i, k in enumerate(key) if k is Ellipsis]
    if len(ellipsis) > 1:
        raise IndexError(
            f"an index can only have a single ellipsis ('...'), {len(ellipsis)} given"
        )
    else:
        # expand Ellipsis wherever it is
        len_key -= len(ellipsis)
        res_dim_cnt = ndim - len_key
        res_dims = res_dim_cnt * (slice(None),)
        ellipsis = ellipsis[0] if ellipsis else None

    # check for correct dimensionality
    if ndim and res_dim_cnt < 0:
        raise IndexError(
            f"too many indices for array: array is {ndim}-dimensional, but {len_key} were indexed"
        )

    # slices to build resulting key
    k1 = slice(ellipsis)
    k2 = slice(len_key, None) if ellipsis is None else slice(ellipsis + 1, None)
    return key[k1] + res_dims + key[k2]


def _expanded_indexer(key, ndim, shape=None, allow_growth=False):
    """Expand indexing key to tuple with length equal the number of dimensions."""
    key = _expand_ellipsis(key, ndim)

    # convert remaining integer indices to slices, checking bounds if shape given
    # Keep scalar indexers intact for validation by the backend.
    sizes = (None,) * len(key) if shape is None or ndim == 0 else shape
    return tuple(_int_to_slice(k, n, allow_growth) for k, n in zip(key, sizes))


def _int_to_slice(k, size=None, allow_growth=False):
    """Convert an integer index to the equivalent one-element slice."""
    if not isinstance(k, (int, np.integer)):
        return k
    k = int(k)
    if size is not None and (k < -size or (k >= size and not allow_growth)):
        raise IndexError(f"index {k} is out of bounds for axis with size {size}")
    # slice(-1, 0) would be empty, so -1 needs an open stop
    return slice(k, None if k == -1 else k + 1)


def _index_by_axis(data, key):
    """Index a NumPy array like an HDF5 dataset, separately along each axis.

    NumPy would move the axis of a list to the front if an integer is given, too.
    """
    key = _expand_ellipsis(key, data.ndim)
    # start with the last axis, as integers remove theirs
    for axis in reversed(range(len(key))):
        data = data[(slice(None),) * axis + (key[axis],)]
    return data


def _parse_backend(path, mode, backend, **kwargs):
    """Parse the 'backend' keyword to File.__init__.

    Parameters
    ----------
    path : path-like
    mode : str
    backend : str
        The backend parameter.

    Returns
    -------
    backend: str
        The backend that is going to be used. If the input backend is
        None, then a value of the H5NETCDF_BACKEND environment
        variable is used.

    """
    is_remote = path.startswith(("http", "hdf5:")) if isinstance(path, str) else False
    driver = kwargs.get("driver")
    if backend not in (None, "pyfive", "h5py", "h5pyd"):
        raise ValueError(
            f"Unknown backend {backend!r} - valid options are: "
            "'pyfive', 'h5py', 'h5pyd'"
        )

    if driver is not None:
        if backend not in [None, "h5py"]:
            msg = f"driver={driver!r} only works with 'h5py' backend, but given backend={backend}."
            raise ValueError(msg)
        else:
            backend = "h5py"

    if is_remote and backend is None and driver is None:
        backend = "h5pyd"

    if backend is None:
        read_backend = os.environ.get("H5NETCDF_READ_BACKEND", "h5py")
        write_backend = os.environ.get("H5NETCDF_WRITE_BACKEND", "h5py")
        backend = read_backend if mode == "r" else write_backend

    no_backend = {
        "pyfive": no_pyfive,
        "h5py": no_h5py,
        "h5pyd": no_h5pyd,
    }

    if no_backend.get(backend, False):
        raise ImportError(
            f"No module named {backend!r}, backend not available. "
            f"Please install {backend!r} into your Python environment."
        )

    return backend


def _get_track_order(backend):
    """
    In h5netcdf version 0.12.0 and earlier, order tracking was disabled in
    HDF5 file. As this is a requirement for the current netCDF4 standard,
    it has been enabled without deprecation as of version 0.13.0 (:issue:`128`).

    Datasets created with h5netcdf version 0.12.0 that are opened with
    newer versions of h5netcdf will continue to disable order tracker.

    If an h5py File object is passed in, closing the h5netcdf wrapper will
    not close the h5py File. In other cases, closing the h5netcdf File object
    does close the underlying file.

    """
    # 2022/01/09
    # netCDF4 wants the track_order parameter to be true
    # through this might be getting relaxed in a more recent version of the
    # standard
    # https://github.com/Unidata/netcdf-c/issues/2054
    # https://github.com/h5netcdf/h5netcdf/issues/128
    # h5py versions less than 3.7.0 had a bug that limited the number of
    # attributes when track_order was set to true by default.
    # However, setting track_order to True helps with compatibility
    # with netcdf4-c and generally, keeping track of how things were added
    # to the dataset.
    # https://github.com/h5netcdf/h5netcdf/issues/136#issuecomment-1017457067
    if backend == "h5py":
        import h5py

        track_order = version.parse(h5py.__version__) >= version.parse("3.7.0")
    elif backend == "h5pyd":
        import h5pyd

        track_order = version.parse(h5pyd.__version__) >= version.parse("0.21.0")
    else:
        track_order = None

    return track_order


class BaseObject:
    def __init__(self, parent, name):
        self._parent_ref = weakref.ref(parent)
        self._root_ref = weakref.ref(parent._root)
        self._h5path = _join_h5paths(parent._h5path, name)

    @property
    def _parent(self):
        return self._parent_ref()

    @property
    def _root(self):
        return self._root_ref()

    @property
    def _h5ds(self):
        # Always refer to the root file and store not h5py object
        # subclasses:
        return self._root._h5file[self._h5path]

    @property
    def _backend(self):
        return self._root._backend

    @property
    def name(self):
        """Return object name."""
        name = self._h5ds.name

        from .legacyapi import Dataset

        if isinstance(self._parent._root, Dataset) and len(name) > 1:
            name = name.rsplit("/", 1)[-1]

        return name

    @_readonly_cached_property
    def dtype(self):
        """Return NumPy dtype giving object’s dtype."""
        return self._h5ds.dtype


_h5type_mapping = {
    "H5T_INTEGER": 0,
    "H5T_FLOAT": 1,
    "H5T_STRING": 3,
    "H5T_COMPOUND": 6,
    "H5T_ENUM": 8,
    "H5T_VLEN": 9,
}


def _get_h5usertype_identifier(h5type):
    """Return H5 Type Identifier from given H5 Datatype."""
    module = h5type.__module__
    if module.startswith("h5py.") or module.startswith("pyfive."):
        # h5py/pyfive first
        h5typeid = h5type.id.get_class()
    elif module.startswith("h5pyd."):
        # h5pyd second
        h5typeid = _h5type_mapping[h5type.id.type_json["class"]]
    return h5typeid


def _get_h5dstype_identifier(h5type):
    """Return H5 Type Identifier from given H5 Dataset."""
    module = h5type.__module__
    if module.startswith("h5py."):
        h5typeid = h5type.id.get_type().get_class()
    elif module.startswith("h5pyd."):
        h5typeid = _h5type_mapping[h5type.id.type_json["class"]]
    elif module.startswith("pyfive."):
        h5typeid = h5type.id.get_type().type_id

    return h5typeid


class UserType(BaseObject):
    _cls_name = "h5netcdf.UserType"

    @property
    def name(self):
        """Return user type name."""
        # strip hdf5 path
        return super().name.split("/")[-1]

    def __repr__(self):
        if self._parent._root._closed:
            return f"<Closed {self._cls_name!r}>"
        header = f"<class {self._cls_name!r}: name = {self.name!r}, numpy dtype = {self.dtype!r}"
        return header

    @property
    def _h5type_identifier(self):
        """Returns type identifier.

        See https://api.h5py.org/h5t.html#datatype-class-codes and
        https://docs.hdfgroup.org (enum H5T_class_t)

        """
        return _get_h5usertype_identifier(self._h5ds)

    @property
    def _h5datatype(self):
        """Returns comparable h5type.

        - DatatypeID for h5py
        - (dtype, dtype.metadata) for h5pyd
        """
        if self._root._h5py.__name__ == "h5py":
            return self._h5ds.id
        else:
            return self.dtype, self.dtype.metadata


class EnumType(UserType):
    _cls_name = "h5netcdf.EnumType"

    @property
    def enum_dict(self):
        """Dictionary containing the Enum field/value pairs."""
        return self.dtype.metadata["enum"]

    def __repr__(self):
        return super().__repr__() + f", fields / values = {self.enum_dict!r}"


class VLType(UserType):
    _cls_name = "h5netcdf.VLType"


def _string_to_char_array_dtype(dtype):
    """Converts fixed string to char array dtype."""
    if dtype.kind == "c":
        return None
    return np.dtype(
        {
            name: (
                np.dtype(("S1", fmt.itemsize)) if fmt.kind == "S" else fmt,
                offset,
            )
            for name, (fmt, offset) in dtype.fields.items()
        }
    )


def _char_array_to_string_dtype(dtype):
    """Converts char array to fixed string dtype."""
    if dtype.kind == "c":
        return None
    return np.dtype(
        {
            name: (
                np.dtype(f"S{fmt.shape[0]}") if fmt.base == "S1" else fmt,
                offset,
            )
            for name, (fmt, offset) in dtype.fields.items()
        }
    )


class CompoundType(UserType):
    _cls_name = "h5netcdf.CompoundType"

    @property
    def dtype_view(self):
        return _char_array_to_string_dtype(self.dtype)


class BaseVariable(BaseObject):
    def __init__(self, parent, name, dimensions=None):
        super().__init__(parent, name)
        self._dimensions = dimensions
        self._initialized = True

    @property
    def name(self):
        """Return variable name."""
        # fix name if _nc4_non_coord_
        return super().name.replace("_nc4_non_coord_", "")

    def _lookup_dimensions(self):
        # opening the HDF5 dataset is costly, so do it only once
        h5ds = self._h5ds
        attrs = h5ds.attrs
        # coordinate variable and dimension, eg. 1D ("time") or 2D string variable
        if (
            "_Netcdf4Coordinates" in attrs
            and attrs.get("CLASS", None) == b"DIMENSION_SCALE"
        ):
            order_dim = {
                value._dimid: key for key, value in self._parent._all_dimensions.items()
            }
            return tuple(
                order_dim[coord_id] for coord_id in attrs["_Netcdf4Coordinates"]
            )
        # normal variable carrying DIMENSION_LIST
        # extract hdf5 file references and get objects name
        if "DIMENSION_LIST" in attrs:
            # check if malformed variable and raise
            if _unlabeled_dimension_mix(h5ds) == "labeled":
                # If a dimension has attached more than one scale for some reason, then
                # take the last one. This is in line with netcdf-c and netcdf4-python.
                return tuple(
                    self._parent._get_dimension_name_from_ref(ref[-1])
                    for ref in list(attrs.get("DIMENSION_LIST", []))
                )

        # need to use the h5ds name here to distinguish from collision dimensions
        child_name = h5ds.name.split("/")[-1]
        if child_name in self._parent._all_dimensions:
            return (child_name,)

        dims = []
        phony_dims = defaultdict(int)
        for axis, dim in enumerate(h5ds.dims):
            if len(dim):
                name = _name_from_dimension(dim)
            else:
                # if unlabeled dimensions are found
                if self._root._phony_dims_mode is None:
                    raise ValueError(
                        f"variable {self.name!r} has no dimension scale "
                        f"associated with axis {axis}. \n"
                        f"Use phony_dims='sort' for sorted naming or "
                        f"phony_dims='access' for per access naming."
                    )
                else:
                    # get current dimension
                    dimsize = h5ds.shape[axis]
                    # get dimension names
                    dim_names = [
                        d.name
                        # for phony dims we need to look only in the current group
                        for d in self._parent._all_dimensions.maps[0].values()
                        if d.size == dimsize
                    ]
                    # extract wanted dimension name
                    name = dim_names[phony_dims[dimsize]].split("/")[-1]
                    phony_dims[dimsize] += 1
            dims.append(name)
        return tuple(dims)

    def _attach_dim_scales(self):
        """Attach dimension scales"""
        for n, dim in enumerate(self.dimensions):
            # find and attach dimensions also in parent groups
            self._h5ds.dims[n].attach_scale(self._parent._all_dimensions[dim]._h5ds)

    def _attach_coords(self):
        dims = self.dimensions
        # find dimensions also in parent groups
        coord_ids = np.array(
            [self._parent._all_dimensions[d]._dimid for d in dims],
            "int32",
        )
        # add _Netcdf4Coordinates for multi-dimensional coordinate variables
        # or for (one-dimensional) coordinates
        if len(coord_ids) >= 1:
            self._h5ds.attrs["_Netcdf4Coordinates"] = coord_ids

    def _maybe_resize_dimensions(self, key, value):
        """Resize according to given (expanded) key with respect to variable dimensions.

        Parameters
        ----------
        key : Tuple[slice]
            Indexing key
        value : array-like
            Values to be written.
        """
        new_shape = ()
        v = np.asarray(value)
        value_shape = (1,) * (self.ndim - v.ndim) + v.shape
        for i, dim in enumerate(self.dimensions):
            # is unlimited dimensions (check in all dimensions)
            if self._parent._all_dimensions[dim].isunlimited():
                if any(b is not None and b < 0 for b in (key[i].start, key[i].stop)):
                    # negative positions count from the end of the shared
                    # dimension, so extend the variable to the dimension size
                    new_max = max(
                        self._parent._all_dimensions[dim].size, self._h5ds.shape[i]
                    )
                    # Negative slices cannot grow the shared dimension.
                    selection_size = len(range(*key[i].indices(new_max)))
                    if v.ndim <= self.ndim and value_shape[i] not in (
                        1,
                        selection_size,
                    ):
                        raise IndexError("shape of data does not conform to slice")
                elif key[i].stop is None:
                    # if stop is None, get dimensions from value,
                    # they must match with variable dimension
                    if v is None:
                        v = np.asarray(value)
                    if v.ndim == self.ndim:
                        extent = v.shape[i]
                        # A nonempty write to [start:] ends at start + length.
                        start = key[i].start
                        if extent and start is not None and key[i].step in (None, 1):
                            extent += operator.index(start)
                        new_max = max(extent, self._h5ds.shape[i])
                    elif v.ndim == 0:
                        # for scalar values we take the current dimension size
                        # (check in all dimensions)
                        new_max = self._parent._all_dimensions[dim].size
                        # but for compatibility with netcdf4-python/netcdf-c
                        # we set at least 1
                        if new_max == 0:
                            new_max = 1
                    else:
                        raise IndexError("shape of data does not conform to slice")
                else:
                    new_max = max(key[i].stop, self._h5ds.shape[i])
                new_shape += (new_max,)
            else:
                new_shape += (self._parent._all_dimensions[dim].size,)

        # Validate every axis before growing a coordinate dimension.
        # Other variables retain their stored sizes, as in netCDF4.
        for dim, size in zip(self.dimensions, new_shape):
            if self.name == dim and len(self._parent._all_dimensions[dim]) < size:
                self._parent.resize_dimension(dim, size)

        # increase variable size if shape is changing
        if self._h5ds.shape != new_shape:
            self._h5ds.resize(new_shape)

    def _add_fillvalue(self, fillvalue):
        """Add _FillValue attribute.

        This method takes care of adding fillvalue with the wanted
        variable dtype.
        """

        # trying to create correct type of fillvalue
        if self.dtype is str:
            value = fillvalue
        else:
            # todo: this always checks for dtype.metadata
            string_info = self._root._h5py.check_string_dtype(self.dtype)
            enum_info = self._root._h5py.check_enum_dtype(self.dtype)
            if (
                string_info
                and string_info.length is not None
                and string_info.length > 1
            ):
                # fixed length string
                value = fillvalue
            elif string_info and string_info.length is None:
                # variable length string
                value = fillvalue
            elif enum_info:
                value = fillvalue
                if self._root._h5py.__name__ == "h5py":
                    _create_enum_dataset_attribute(
                        self, "_FillValue", value, self.datatype
                    )
                    return
            else:
                value = self.dtype.type(fillvalue)

        self.attrs["_FillValue"] = value

    @property
    def dimensions(self):
        """Return variable dimension names."""
        if self._dimensions is None:
            self._dimensions = self._lookup_dimensions()
        return self._dimensions

    @property
    def shape(self):
        """Return current sizes of all variable dimensions."""
        # return actual dimensions sizes, this is in line with netcdf4-python
        return tuple([self._parent._all_dimensions[d].size for d in self.dimensions])

    @property
    def ndim(self):
        """Return number of variable dimensions."""
        return len(self.shape)

    def __len__(self):
        return self.shape[0]

    @property
    def _h5type_identifier(self):
        """Returns type identifier.

        See https://api.h5py.org/h5t.html#datatype-class-codes and
        https://docs.hdfgroup.org (enum H5T_class_t)

        """
        return _get_h5dstype_identifier(self._h5ds)

    @property
    def _h5datatype(self):
        """Returns comparable h5type.

        This property can be used to compare two variables/datatypes or
        a variable and a datatype for equality of the underlying datatype.

        - DatatypeID for h5py
        - (dtype, dtype.metadata) for h5pyd
        """
        if self._root._h5py.__name__ == "h5py":
            return self._h5ds.id.get_type()
        else:
            return self.dtype, self.dtype.metadata

    @property
    def datatype(self):
        """Return datatype.

        Returns numpy dtype (for primitive types) or VLType/CompoundType/EnumType
        instance (for compound, vlen or enum data types).
        """
        # this is really painful as we have to iterate over all types
        # and check equality
        if self._backend is not None:
            usertype = self._parent._get_usertype_dict(self._h5type_identifier)
            if usertype is not None:
                for tid in usertype.values():
                    if self._h5datatype == tid._h5datatype:
                        return tid

        return self.dtype

    def _get_padding(self, key):
        """Return padding if needed, defaults to False."""
        padding = False
        # field names do not select along a dimension, empty datasets have no shape
        if self._h5ds.shape is not None and not any(
            isinstance(k, str) for k in np.index_exp[key]
        ):
            key0 = _expanded_indexer(key, self.ndim)
            # extract max shape of key vs hdf5-shape
            h5ds_shape = self._h5ds.shape
            shape = self.shape

            # see https://github.com/pydata/xarray/issues/7154
            # see https://github.com/pydata/xarray/issues/10867
            # first get maximum index
            def _get_max_index(k):
                # Return the maximum index for ndarray, list, slice, or int,
                # handling empty arrays/lists safely
                if isinstance(k, (np.ndarray, list)) and np.asarray(k).dtype == bool:
                    # a mask covers the full dimension
                    return None
                elif isinstance(k, np.ndarray):
                    if k.size == 0 or k.min() < 0:
                        return None
                    return k.max() + 1
                elif isinstance(k, list):
                    return max(k) + 1 if k and min(k) >= 0 else None
                elif isinstance(k, slice):
                    # Negative bounds refer to the full netCDF dimension, not
                    # the potentially shorter HDF5 dataset or partial padding.
                    if any(v is not None and v < 0 for v in (k.start, k.stop)):
                        return None
                    return k.stop
                elif isinstance(k, int):
                    return k + 1
                else:
                    return None

            max_index = [_get_max_index(k) for k in key0]

            # second convert to max shape
            # we take the minimum of shape vs max_index to not return
            # slices larger than expected data
            max_shape = tuple(
                s if k is None else min(s, k) for s, k in zip(shape, max_index)
            )

            # check if hdf5 dataset dimensions are smaller than
            # their respective netcdf dimensions
            sdiff = [d0 - d1 for d0, d1 in zip(max_shape, h5ds_shape)]
            # set negative values to zero
            sdiff = np.maximum(sdiff, 0)
            # create padding only if hdf5 dataset is smaller than netcdf dimension
            if sum(sdiff):
                padding = [(0, s) for s in sdiff]
        return padding

    def _get_object_fillvalue(self):
        """Return the fillvalue of a type with variable-length data.

        h5py returns freed memory for a defined fillvalue of these types, so it
        is read from the attribute.
        """
        attr = self._h5ds.attrs.get("_FillValue")
        dtype = self._h5ds.dtype
        if isinstance(attr, np.ndarray) and attr.size and attr.dtype == dtype:
            return attr.flat[0]
        defined = self._h5ds.id.get_create_plist().fill_value_defined()
        if defined == self._root._h5py.h5d.FILL_VALUE_USER_DEFINED:
            return np.zeros((), dtype=dtype)[()]
        return self._h5ds.fillvalue

    def _get_padded(self, h5ds, padding, decode=False):
        """Read the whole dataset and pad it with the fillvalue."""
        dtype = self._h5ds.dtype
        string_info = self._root._h5py.check_string_dtype(dtype)
        if self._backend == "h5py" and string_info is None and dtype.hasobject:
            fillvalue = self._get_object_fillvalue()
        else:
            fillvalue = self._h5ds.fillvalue
        if string_info and string_info.length is None:
            # h5pyd returns 0 if no fillvalue is defined
            if not isinstance(fillvalue, (bytes, str)):
                fillvalue = b""
            if decode and isinstance(fillvalue, bytes):
                fillvalue = fillvalue.decode("utf-8")
        elif self._backend != "pyfive" and not isinstance(fillvalue, np.ndarray):
            # h5py returns None and h5pyd 0 for other variable-length types
            base = self._root._h5py.check_vlen_dtype(dtype)
            if base is not None:
                fillvalue = np.empty(0, dtype=base)

        data = h5ds[...]
        # The zero-dimensional array keeps the fillvalue of a variable-length
        # type, which is an array itself, in one piece.
        fill = np.zeros((), dtype=data.dtype)
        # pyfive and h5pyd return 0 if no fillvalue is defined, which would be
        # stored as b"0" in fixed-length strings
        if data.dtype.kind not in "SV" or not isinstance(fillvalue, (int, np.integer)):
            fill[()] = fillvalue
        padded = np.empty(
            [size + after for size, (_, after) in zip(data.shape, padding)],
            dtype=data.dtype,
        )
        padded[...] = fill
        padded[tuple(slice(size) for size in data.shape)] = data
        return padded

    def __array__(self, *args, **kwargs):
        return self._h5ds.__array__(*args, **kwargs)

    def __getitem__(self, key):
        from .legacyapi import Dataset

        if isinstance(self._parent._root, Dataset):
            # this is only for legacyapi
            # fix boolean indexing for affected versions
            # https://github.com/h5py/h5py/pull/2079
            # https://github.com/h5netcdf/h5netcdf/pull/125/
            if self._backend == "h5py":
                h5py_version = version.parse(self._root._h5py.__version__)
                if version.parse("3.0.0") <= h5py_version < version.parse("3.7.0"):
                    key = _transform_1d_boolean_indexers(key)

        h5ds = self._h5ds
        decode = False
        if getattr(self._root, "decode_vlen_strings", False):
            string_info = self._root._h5py.check_string_dtype(h5ds.dtype)
            decode = bool(string_info and string_info.length is None)
            # pyfive backend has already dealt with strings
            if decode and self._backend != "pyfive":
                h5ds = h5ds.asstr()

        # apply padding with fillvalue (both api)
        if padding := self._get_padding(key):
            data = _index_by_axis(self._get_padded(h5ds, padding, decode), key)
        else:
            data = h5ds[key]

        if (
            isinstance(self.datatype, CompoundType)
            and (view := self.datatype.dtype_view) is not None
        ):
            return data.view(view)
        return data

    def __setitem__(self, key, value):
        from .legacyapi import Dataset

        # check if provided values match enumtype values
        if enum_dict := self._root._h5py.check_enum_dtype(self.dtype):
            mask = np.isin(value, list(enum_dict.values()))
            wrong = set(np.asanyarray(value)[~mask])
            if not mask.all():
                raise ValueError(
                    f"Trying to assign illegal value(s) {wrong!r} to Enum variable {self.name!r}."
                    f" Valid values are {dict(enum_dict)!r}."
                )

        if isinstance(self._parent._root, Dataset):
            # resize on write only for legacyapi
            resize_key = _transform_1d_boolean_indexers(
                _expanded_indexer(key, self.ndim, self.shape, allow_growth=True)
            )
            self._maybe_resize_dimensions(resize_key, value)
            # check integer indices against the resized shape
            key = _transform_1d_boolean_indexers(
                _expanded_indexer(key, self.ndim, self._h5ds.shape)
            )

        if (
            isinstance(self.datatype, CompoundType)
            and (view := _string_to_char_array_dtype(self.datatype.dtype)) is not None
        ):
            self._h5ds[key] = value.view(view)
        else:
            # write with low-level API for CLASSIC format
            if (
                self._root._format == "NETCDF4_CLASSIC"
                and self.dtype.kind in ["S", "U"]
                and self._root._h5py.__name__ == "h5py"
            ):
                # h5py expects np.ndarray
                value = np.asanyarray(value)
                self._h5ds.id.write(
                    h5py.h5s.ALL, h5py.h5s.ALL, value, mtype=self._h5ds.id.get_type()
                )
            else:
                self._h5ds[key] = value

    @property
    def attrs(self):
        """Return variable attributes."""
        return Attributes(
            self._h5ds.attrs,
            self._root._check_valid_netcdf_dtype,
            self._root._h5py,
            format=self._root._format,
        )

    _cls_name = "h5netcdf.Variable"

    def __repr__(self):
        if self._parent._root._closed:
            return f"<Closed {self._cls_name}>"
        header = f"<{self._cls_name} {self.name!r}: dimensions {self.dimensions}, shape {self.shape}, dtype {self.dtype}>"
        return "\n".join(
            [header]
            + ["Attributes:"]
            + [f"    {k}: {v!r}" for k, v in self.attrs.items()]
        )


class Variable(BaseVariable):
    @_readonly_cached_property
    def chunks(self):
        if self.shape == ():
            # In HSDS, the layout can be chunked even for scalar datasets, but with only a single chunk.
            # Return None for scalar datasets since they shall be handled as non-chunked.
            assert self._h5ds.chunks in (None, (), (1,))
            return None
        return self._h5ds.chunks

    @_readonly_cached_property
    def compression(self):
        return self._h5ds.compression

    @_readonly_cached_property
    def compression_opts(self):
        return self._h5ds.compression_opts

    @_readonly_cached_property
    def fletcher32(self):
        return self._h5ds.fletcher32

    @_readonly_cached_property
    def shuffle(self):
        return self._h5ds.shuffle

    def filters(self):
        """Return HDF5 filter parameters dictionary, matching netCDF4's var.filters() API.

        Returns a dictionary with compression flags (zlib, szip, bzip2, blosc, zstd)
        and complevel, matching the format returned by netCDF4's var.filters() method.
        Returns None if no filters are present.
        """
        # These filters were obtained by opening the same file with netCDF4 and
        # calling the filter method there
        filters_dict = {
            "zlib": False,
            "szip": False,
            "bzip2": False,
            "blosc": False,
            "zstd": False,
            "shuffle": self._h5ds.shuffle,
            "fletcher32": self._h5ds.fletcher32,
        }

        if self._h5ds.compression == "gzip":
            filters_dict["zlib"] = True
            filters_dict["complevel"] = self._h5ds.compression_opts

        h5py_filters = getattr(self._h5ds, "_filters", {})
        # These don't really get defined in h5py
        # https://github.com/HDFGroup/hdf5_plugins/blob/master/docs/RegisteredFilterPlugins.md
        HDF5_FILTER_TO_COMPRESSION = {
            "1": "zlib",
            "2": "szip",
            "307": "bzip2",
            "32004": "blosc",
            "32015": "zstd",
            # They might return the filter as a string, not as a code
            "zlib": "zlib",
            "szip": "szip",
            "bzip2": "bzip2",
            "blosc": "blosc",
            "zstd": "zstd",
        }
        for filter_id, filter_opts in h5py_filters.items():
            compression_name = HDF5_FILTER_TO_COMPRESSION.get(filter_id, None)
            if compression_name is not None:
                filters_dict[compression_name] = True
                if filter_opts and len(filter_opts) > 0:
                    filters_dict["complevel"] = filter_opts[0]

        return filters_dict


class _LazyObjectLookup(Mapping):
    def __init__(self, parent, object_cls):
        self._parent_ref = weakref.ref(parent)
        self._object_cls = object_cls
        self._objects = OrderedDict()

    @property
    def _parent(self):
        return self._parent_ref()

    def __setitem__(self, name, obj):
        self._objects[name] = obj

    def add(self, name):
        self._objects[name] = None

    def __iter__(self):
        for name in self._objects:
            # fix variable name for variable which clashes with dim name
            yield name.replace("_nc4_non_coord_", "")

    def __len__(self):
        return len(self._objects)

    def __getitem__(self, key):
        # check for _nc4_non_coord_ variable
        if key not in self._objects and "_nc4_non_coord_" + key in self._objects:
            key = "_nc4_non_coord_" + key
        if self._objects[key] is not None:
            return self._objects[key]
        else:
            self._objects[key] = self._object_cls(self._parent, key)
            return self._objects[key]


def _netcdf_dimension_but_not_variable(h5py_dataset):
    name = h5py_dataset.attrs.get("NAME", b"")
    # h5pyd returns str instead of bytes
    if isinstance(name, str):
        name = name.encode("ascii")
    return NOT_A_VARIABLE in name


def _unlabeled_dimension_mix(h5py_dataset):
    # check if dataset has dims and get it
    dimlist = getattr(h5py_dataset, "dims", [])
    if not dimlist:
        status = "nodim"
    else:
        dimset = {len(j) for j in dimlist}
        # either all dimensions have exactly one scale
        # or all dimensions have no scale
        if dimset ^ {0} == set():
            status = "unlabeled"
        elif dimset & {0}:
            name = h5py_dataset.name.split("/")[-1]
            raise ValueError(
                f"malformed variable {name} has mixing of labeled and "
                "unlabeled dimensions."
            )
        else:
            status = "labeled"

    return status


def _check_dtype(group, dtype):
    """Check and handle dtypes when adding variable to given group.

    Raises errors and issues warnings according to given dtype.
    """

    if dtype == np.bool_:
        # never warn since h5netcdf has always errored here
        _invalid_netcdf_feature(
            "boolean dtypes",
            group._root.invalid_netcdf,
        )
    else:
        group._root._check_valid_netcdf_dtype(dtype)

    # we only allow h5netcdf user types, not named h5py.Datatype
    if isinstance(dtype, group._root._h5py.Datatype):
        raise TypeError(
            f"Argument dtype {dtype!r} is not allowed. "
            f"Please provide h5netcdf user type or numpy compatible type."
        )

    # is user type is given extract underlying h5py object
    # we just use the h5py user type here
    if isinstance(dtype, (EnumType, VLType, CompoundType)):
        h5type = dtype._h5ds
        if dtype._root._h5file.filename != group._root._h5file.filename:
            raise TypeError(
                f"Given dtype {dtype} is not committed into current file"
                f" {group._root._h5file.filename}. Instead it's committed into"
                f" file {dtype._root._h5file.filename}"
            )
        # check if committed type can be accessed in current group hierarchy
        user_type = group._get_usertype(h5type)
        if user_type is None:
            msg = (
                f"Given dtype {dtype.name!r} is not accessible in current group"
                f" {group._h5group.name!r} or any parent group. Instead it's defined at"
                f" {h5type.name!r}. Please create it in the current or any parent group."
            )
            raise TypeError(msg)
        # this checks for committed types which are overridden by re-definitions
        elif (actual := user_type._h5ds.name) != h5type.name:
            msg = (
                f"Given dtype {dtype.name!r} is defined at {h5type.name!r}."
                f" Another dtype with same name is defined at {actual!r} and"
                f" would override it."
            )
            raise TypeError(msg)
    elif np.dtype(dtype).kind == "c":
        itemsize = np.dtype(dtype).itemsize
        try:
            width = {8: "FLOAT", 16: "DOUBLE"}[itemsize]
        except KeyError as e:
            raise TypeError(
                "Currently only 'complex64' and 'complex128' dtypes are allowed."
            ) from e
        dname = f"_PFNC_{width}_COMPLEX_TYPE"
        # todo check compound type for existing complex types
        #  which may be used here
        # if dname is not available in current group-path
        # create and commit type in current group
        if dname not in group._all_cmptypes:
            dtype = group.create_cmptype(dtype, dname).dtype

    return dtype


def _check_fillvalue(group, fillvalue, dtype):
    """Handles fillvalues when adding variable to given group.

    Raises errors and issues warnings according to
    given fillvalue and dtype.
    """

    # handling default fillvalues for legacyapi
    # see https://github.com/h5netcdf/h5netcdf/issues/182
    from .legacyapi import Dataset, _get_default_fillvalue

    stacklevel = 5 if isinstance(group._root, Dataset) else 4

    h5fillvalue = fillvalue

    # if no fillvalue is provided take netcdf4 default values for legacyapi
    if fillvalue is None:
        if isinstance(group._root, Dataset):
            h5fillvalue = _get_default_fillvalue(dtype)

    # handling for EnumType
    if dtype is not None and isinstance(dtype, EnumType):
        if fillvalue is None:
            # 1. we need to warn the user that writing enums with default values
            # which are defined in the enum dict will mask those values
            if (h5fillvalue or 0) in dtype.enum_dict.values():
                reverse = {v: k for k, v in dtype.enum_dict.items()}
                msg = (
                    f"Creating variable with default fill_value {h5fillvalue or 0!r}"
                    f" which IS defined in enum type {dtype!r}."
                    f" This will mask entry {{{reverse[h5fillvalue or 0]!r}: {h5fillvalue or 0!r}}}."
                )
                warnings.warn(msg, stacklevel=stacklevel)
            else:
                # 2. we need to raise if the default fillvalue is not within the enum dict
                if (
                    h5fillvalue is not None
                    and h5fillvalue not in dtype.enum_dict.values()
                ):
                    msg = (
                        f"Creating variable with default fill_value {h5fillvalue!r}"
                        f" which IS NOT defined in enum type {dtype!r}."
                        f" Please provide a fitting fill_value or enum type."
                    )
                    raise ValueError(msg)
                if h5fillvalue is None and 0 not in dtype.enum_dict.values():
                    # 3. we should inform the user that a fillvalue of '0'
                    # will be interpreted as _UNDEFINED in netcdf-c
                    # if it is not defined in the enum dict
                    msg = (
                        f"Creating variable with default fill_value {0!r}"
                        f" which IS NOT defined in enum type {dtype!r}."
                        f" Value {0!r} will be interpreted as '_UNDEFINED' by netcdf-c."
                    )
                    warnings.warn(msg, stacklevel=stacklevel)
        else:
            if h5fillvalue not in dtype.enum_dict.values():
                # 4. we should inform the user that a fillvalue of '0'
                # will be interpreted as _UNDEFINED in netcdf-c
                # if it is not defined in the enum dict
                if h5fillvalue == 0:
                    msg = (
                        f"Creating variable with specified fill_value {h5fillvalue!r}"
                        f" which IS NOT defined in enum type {dtype!r}."
                        f" Value {0!r} will be interpreted as '_UNDEFINED' by netcdf-c."
                    )
                    warnings.warn(msg, stacklevel=stacklevel)
                # 5. we need to raise if the fillvalue is not within the enum_dict
                else:
                    msg = (
                        f"Creating variable with specified fill_value {h5fillvalue!r}"
                        f" which IS NOT defined in enum type {dtype!r}."
                        f" Please provide a matching fill_value or enum type."
                    )
                    raise ValueError(msg)

    if fillvalue is not None:
        # cast to wanted type
        fillvalue = np.array(h5fillvalue).astype(dtype)
        h5fillvalue = fillvalue

    return fillvalue, h5fillvalue


class Group(Mapping):
    _variable_cls = Variable
    _dimension_cls = Dimension
    _enumtype_cls = EnumType
    _vltype_cls = VLType
    _cmptype_cls = CompoundType

    @property
    def _group_cls(self):
        return Group

    def __init__(self, parent, name):
        """Create netCDF4 group.

        Groups are containers by which the netCDF4 (HDF5) files are organized.
        Each group is like a Dataset itself.
        """
        self._parent_ref = weakref.ref(parent)
        self._root_ref = weakref.ref(parent._root)
        self._h5path = _join_h5paths(parent._h5path, name)

        self._dimensions = Dimensions(self)
        # maps file addresses of this group's dimension scales to dimensions
        self._dimensions_by_addr = {}
        self._enumtypes = _LazyObjectLookup(self, self._enumtype_cls)
        self._vltypes = _LazyObjectLookup(self, self._vltype_cls)
        self._cmptypes = _LazyObjectLookup(self, self._cmptype_cls)

        # this map keeps track of all dimensions
        if parent is self:
            self._all_dimensions = ChainMap(self._dimensions)
            self._all_dimensions_by_addr = ChainMap(self._dimensions_by_addr)
            self._all_enumtypes = ChainMap(self._enumtypes)
            self._all_vltypes = ChainMap(self._vltypes)
            self._all_cmptypes = ChainMap(self._cmptypes)

        else:
            self._all_dimensions = parent._all_dimensions.new_child(self._dimensions)
            self._all_dimensions_by_addr = parent._all_dimensions_by_addr.new_child(
                self._dimensions_by_addr
            )
            self._all_h5groups = parent._all_h5groups.new_child(self._h5group)
            self._all_enumtypes = parent._all_enumtypes.new_child(self._enumtypes)
            self._all_vltypes = parent._all_vltypes.new_child(self._vltypes)
            self._all_cmptypes = parent._all_cmptypes.new_child(self._cmptypes)

        self._variables = _LazyObjectLookup(self, self._variable_cls)
        self._groups = _LazyObjectLookup(self, self._group_cls)

        # initialize phony dimension counter
        if self._root._phony_dims_mode is not None:
            phony_dims = Counter()

        for k in self._h5group:
            if self._root._backend == "pyfive":
                # Some backends might have unsupported HDF5
                # features. Either skip over them, or fail.
                unsupported = self._root._unsupported_hdf5_features
                # warnings.filterwarnings("error", message=r"^\w+\s+datatype class not supported\.$", category=UserWarning,)
                try:
                    v = self._h5group[k]
                except NotImplementedError as e:
                    msg = (
                        f"{self._root.backend} backend: Skipping unsupported type "
                        f"of HDF5 variable or dimension {k!r}."
                    )
                    if unsupported == "warn":
                        warnings.warn(msg)
                    elif unsupported == "error":
                        msg2 = (
                            "Consider setting unsupported_hdf5_features='skip' or "
                            "unsupported_hdf5_features='warn'."
                        )
                        e.add_note(" ".join((msg, msg2)))
                        raise e
                    continue
                else:
                    # probably unsupported DataType
                    if v is None:
                        continue
            else:
                v = self._h5group[k]

            if isinstance(v, self._root._h5py.Group):
                # add to the groups collection if this is a h5py(d) Group
                # instance
                self._groups.add(k)
            elif isinstance(v, self._root._h5py.Datatype):
                # add usertypes (enum, vlen, compound)
                self._add_usertype(v)
            else:
                if v.attrs.get("CLASS") == b"DIMENSION_SCALE":
                    # add dimension and retrieve size
                    self._dimensions.add(k)
                    if self._root._can_resolve_dimensions_by_address:
                        addr = self._root._h5py.h5o.get_info(v.id).addr
                        self._dimensions_by_addr[addr] = self._dimensions[k]
                else:
                    if self._root._phony_dims_mode is not None:
                        # check if malformed variable and raise
                        if _unlabeled_dimension_mix(v) == "unlabeled":
                            # if unscaled variable, get phony dimensions
                            phony_dims |= Counter(v.shape)

                if not _netcdf_dimension_but_not_variable(v):
                    if isinstance(v, self._root._h5py.Dataset):
                        self._variables.add(k)

        # iterate over found phony dimensions and create them
        if self._root._phony_dims_mode is not None:
            # retrieve labeled dims count from already acquired dimensions
            labeled_dims = Counter(
                [d._maxsize for d in self._dimensions.values() if not d._phony]
            )
            for size, cnt in phony_dims.items():
                # only create missing dimensions
                for pcnt in range(labeled_dims[size], cnt):
                    name = self._root._phony_dim_count
                    # for sort mode, we need to add precalculated max_dim_id + 1
                    if self._root._phony_dims_mode == "sort":
                        name += self._root._max_dim_id + 1
                    name = f"phony_dim_{name}"
                    self._dimensions.add_phony(name, size)

        self._initialized = True

    @property
    def _root(self):
        return self._root_ref()

    @property
    def _parent(self):
        return self._parent_ref()

    @property
    def _h5group(self):
        # Always refer to the root file and store not h5py object
        # subclasses:
        return self._root._h5file[self._h5path]

    @property
    def _track_order(self):
        if self._root._backend == "h5pyd":
            # track_order is True when create_order is set
            return bool(self._h5group.id.create_order)

        # TODO: make a suggestion to upstream to create a property
        # for files to get if they track the order
        # As of version 3.6.0 this property did not exist
        from h5py.h5p import CRT_ORDER_INDEXED, CRT_ORDER_TRACKED

        gcpl = self._h5group.id.get_create_plist()
        attr_creation_order = gcpl.get_attr_creation_order()
        order_tracked = bool(attr_creation_order & CRT_ORDER_TRACKED)
        order_indexed = bool(attr_creation_order & CRT_ORDER_INDEXED)
        return order_tracked and order_indexed

    @property
    def name(self):
        from .legacyapi import Dataset

        name = self._h5group.name
        # get group name only instead of full path for legacyapi
        if isinstance(self._parent._root, Dataset) and len(name) > 1:
            name = name.split("/")[-1]
        return name

    @property
    def dimensions(self):
        return self._dimensions

    @dimensions.setter
    def dimensions(self, value):
        if self._root._format == "NETCDF4_CLASSIC":
            _check_classic_unlimited(value)

        for k, v in self._all_dimensions.maps[0].items():
            if k in value:
                if v != value[k]:
                    raise ValueError(f"cannot modify existing dimension {k!r}")
            else:
                raise ValueError(
                    f"new dimensions do not include existing dimension {k!r}"
                )
        self._dimensions.update(value)

    def _create_child_group(self, name):
        if name in self:
            raise ValueError(f"unable to create group {name!r} (name already exists)")
        kwargs = {}
        kwargs.update(track_order=self._track_order)

        self._h5group.create_group(name, **kwargs)
        self._groups[name] = self._group_cls(self, name)
        return self._groups[name]

    def _require_child_group(self, name):
        try:
            return self._groups[name]
        except KeyError:
            return self._create_child_group(name)

    def create_group(self, name):
        """Create NetCDF4 group.

        Parameters
        ----------
        name : str
            Name of new group.
        """

        if name.startswith("/"):
            return self._root.create_group(name[1:])
        keys = name.split("/")
        group = self
        for k in keys[:-1]:
            group = group._require_child_group(k)
        return group._create_child_group(keys[-1])

    def _create_child_variable(
        self,
        name,
        dimensions,
        dtype,
        data,
        fillvalue,
        chunks,
        chunking_heuristic,
        **kwargs,
    ):
        if name in self:
            raise ValueError(
                f"unable to create variable {name!r} (name already exists)"
            )
        if data is not None:
            data = np.asarray(data)

        if dtype is None:
            dtype = data.dtype

        # check and handle dtypes
        dtype = _check_dtype(self, dtype)

        if "scaleoffset" in kwargs:
            _invalid_netcdf_feature(
                "scale-offset filters",
                self._root.invalid_netcdf,
            )

        # maybe create new dimensions depending on data
        if data is not None:
            for d, s in zip(dimensions, data.shape):
                # create new dimensions only ever if
                #  - they are not known via parent-groups
                #  - they are given in dimensions
                #  - it's not a coordinate variable, they will get special handling later
                if d not in self._all_dimensions and d in dimensions and d is not name:
                    # calls _create_dimension
                    self.dimensions[d] = s

        # coordinate variable
        need_dim_adding = False
        if dimensions:
            for dim in dimensions:
                if name not in self._all_dimensions and name == dim:
                    need_dim_adding = True

        # variable <-> dimension name clash
        if name in self._dimensions and (
            name not in dimensions or (len(dimensions) > 1 and dimensions[0] != name)
        ):
            h5name = "_nc4_non_coord_" + name
        else:
            h5name = name

        # get shape from all dimensions
        shape = tuple(self._all_dimensions[d].size for d in dimensions)
        maxshape = tuple(self._all_dimensions[d]._maxsize for d in dimensions if d)

        # If it is passed directly it will change the default compression
        # settings.
        if shape != maxshape:
            kwargs["maxshape"] = maxshape

        has_unsized_dims = 0 in shape
        if has_unsized_dims and chunks in {None, True}:
            if chunking_heuristic in [None, "h5netcdf"]:
                chunks = _get_default_chunksizes(shape, dtype)
            elif chunking_heuristic == "h5py":
                # do nothing -> h5py will handle chunks internally
                pass
            else:
                raise ValueError(
                    f"got unrecognized value {chunking_heuristic} for chunking_heuristic argument "
                    '(has to be "h5py" or "h5netcdf")'
                )

        # Clear dummy HDF5 datasets with this name that were created for a
        # dimension scale without a corresponding variable.
        # Keep the references, to re-attach later
        refs = None
        dimid = None
        if h5name in self._dimensions and h5name in self._h5group:
            refs = self._dimensions[name]._scale_refs
            dimid = self._dimensions[name]._h5ds.attrs.get("_Netcdf4Dimid", None)
            self._dimensions[name]._detach_scale()
            del self._h5group[name]

        kwargs.update(dict(track_order=self._parent._track_order))

        # fill value handling
        fillvalue, h5fillvalue = _check_fillvalue(self, fillvalue, dtype)

        # create hdf5 variable
        # for classic format string types write with low level API
        if (
            self._root._format == "NETCDF4_CLASSIC"
            and np.dtype(dtype).kind in ["S", "U"]
            and self._root._h5py.__name__ == "h5py"
        ):
            _create_classic_string_dataset(
                self._h5group._id, h5name, data, shape, chunks
            )
        elif self._root._h5py.__name__ == "h5py" and isinstance(dtype, EnumType):
            # use low level API for creating ENUMS
            _create_enum_dataset(self, h5name, shape, dtype, h5fillvalue)
        else:
            self._h5group.create_dataset(
                h5name,
                shape,
                dtype=dtype,
                data=data,
                chunks=chunks,
                fillvalue=h5fillvalue,
                **kwargs,
            )

        # create variable class instance
        variable = self._variable_cls(self, h5name, dimensions)
        self._variables[h5name] = variable

        # need to put coordinate variable into dimensions
        if need_dim_adding:
            self._dimensions.add(name)

        # Re-create dim-scale and re-attach references to coordinate variable.
        if name in self._all_dimensions and h5name in self._h5group:
            if dimid is not None:
                self._all_dimensions[name]._create_scale(dimid=dimid)
            if refs is not None:
                self._all_dimensions[name]._attach_scale(refs)
            # re-attach coords for dimension scales
            variable._attach_coords()

        # In case of data variables attach dim_scales and coords.
        if name in self.variables and h5name not in self._dimensions:
            variable._attach_dim_scales()
            variable._attach_coords()

        # add fillvalue attribute to variable
        if fillvalue is not None:
            variable._add_fillvalue(fillvalue)

        return variable

    def create_variable(
        self,
        name,
        dimensions=(),
        dtype=None,
        data=None,
        fillvalue=None,
        chunks=None,
        chunking_heuristic=None,
        **kwargs,
    ):
        """Creates a new variable.

        Parameters
        ----------
        name : str
            Name of the new variable. If given as a path, intermediate groups will be created,
            if not existent.
        dimensions : tuple
            Tuple containing dimension name strings. Defaults to empty tuple, effectively
            creating a scalar variable.
        dtype : numpy.dtype, str, UserType (Enum, VL, Compound), optional
            Datatype of the new variable. Defaults to None.
        fillvalue : scalar, optional
            Specify fillvalue for uninitialized parts of the variable. Defaults to ``None``.
        chunks : tuple, optional
            Tuple of integers specifying the chunksizes of each variable dimension.
        chunking_heuristic : str, optional
            Specify auto-chunking approach. Can be either of ``h5py`` or ``h5netcdf``. Defaults to
            ``h5netcdf``. Discussion on ``h5netcdf`` chunking can be found in (:issue:`52`)
            and (:pull:`127`).
        compression : str, optional
            Compression filter to apply, defaults to ``gzip``. ``zlib`` is an alias for ``gzip``.
        compression_opts : int
            Parameter for compression filter. For ``compression="gzip"``/``compression="zlib"`` Integer from 1 to 9 specifying
            the compression level. Defaults to 4.
        fletcher32 : bool
            If ``True``, HDF5 Fletcher32 checksum algorithm is applied. Defaults to ``False``.
        shuffle : bool, optional
            If ``True``, HDF5 shuffle filter will be applied. Defaults to ``True``.

        Note
        ----
        Please refer to ``h5py`` `documentation`_ for further parameters via keyword arguments.
        Any parameterizations which do not adhere to netCDF4 standard will only work on files
        created with ``invalid_netcdf=True``,

        .. _documentation: https://docs.h5py.org/en/stable/high/dataset.html#creating-datasets


        Returns
        -------
        var : h5netcdf.Variable
            Variable class instance
        """
        # if root-variable
        if name.startswith("/"):
            # handling default fillvalues for legacyapi
            # see https://github.com/h5netcdf/h5netcdf/issues/182
            from .legacyapi import Dataset, _get_default_fillvalue

            if fillvalue is None and isinstance(self._parent._root, Dataset):
                fillvalue = _get_default_fillvalue(dtype)

            if self._root._format == "NETCDF4_CLASSIC" and len(dimensions) == 0:
                raise CompatibilityError(
                    "NETCDF4_CLASSIC format does not allow variables without dimensions."
                )

            return self._root.create_variable(
                name[1:],
                dimensions,
                dtype,
                data,
                fillvalue,
                chunks,
                chunking_heuristic,
                **kwargs,
            )
        # else split groups and iterate child groups
        keys = name.split("/")
        if not keys[-1]:
            raise ValueError("name parameter cannot be an empty string")
        group = self
        for k in keys[:-1]:
            group = group._require_child_group(k)

        # Allow zlib to be an alias for gzip
        # but use getters and setters so as not to change the behavior
        # of the default h5py functions
        if kwargs.get("compression", None) == "zlib":
            kwargs["compression"] = "gzip"

        return group._create_child_variable(
            keys[-1],
            dimensions,
            dtype,
            data,
            fillvalue,
            chunks,
            chunking_heuristic,
            **kwargs,
        )

    def _get_child(self, key):
        try:
            return self.variables[key]
        except KeyError:
            return self.groups[key]

    def __getitem__(self, key):
        if key.startswith("/"):
            return self._root[key[1:]]
        keys = key.split("/")
        item = self
        for k in keys:
            item = item._get_child(k)
        return item

    def __iter__(self):
        yield from self.groups
        yield from self.variables

    def __len__(self):
        return len(self.variables) + len(self.groups)

    @property
    def parent(self):
        return self._parent

    def flush(self):
        self._root.flush()

    sync = flush

    @property
    def groups(self):
        return Frozen(self._groups)

    @property
    def variables(self):
        return Frozen(self._variables)

    def _get_dimension_name_from_ref(self, ref):
        """Return the name of the dimension scale referenced by ``ref``.

        Looking up the name of a referenced object makes HDF5 search the file,
        so for read-only files scales are found by their address among the
        dimensions of this group and its ancestors.
        """
        root = self._root
        if root._can_resolve_dimensions_by_address:
            h5py = root._h5py
            addr = h5py.h5o.get_info(h5py.h5r.dereference(ref, root._h5file.id)).addr
            dim = self._all_dimensions_by_addr.get(addr)
            if dim is not None:
                return dim._name
        # scales outside the netCDF scope of this group, or writable files
        return root._h5file[ref].name.split("/")[-1]

    def _add_usertype(self, h5type):
        """Add usertype to related usertype dict.

        The type is added by name to the dict attached to current group.
        """
        name = h5type.name.split("/")[-1]
        h5typeid = _get_h5usertype_identifier(h5type)
        # add usertype to corresponding dict
        self._get_usertype_dict(h5typeid).maps[0].add(name)

    def _get_usertype(self, h5type):
        """Get usertype from related usertype dict."""
        if self._root._h5py.__name__ == "pyfive":
            if isinstance(h5type.id, self._root._h5py.h5t.TypeEnumID):
                h5typeid = 8
            elif isinstance(h5type.id, self._root._h5py.h5t.TypeCompoundID):
                h5typeid = 6
        else:
            h5typeid = _get_h5usertype_identifier(h5type)
        return self._get_usertype_dict(h5typeid).get(h5type.name.split("/")[-1])

    def _get_usertype_dict(self, h5typeid):
        """Return usertype-dict related to given h5 type identifier.

        See https://api.h5py.org/h5t.html#datatype-class-codes and
        https://docs.hdfgroup.org (enum H5T_class_t)
        """
        return {
            6: self._all_cmptypes,
            8: self._all_enumtypes,
            9: self._all_vltypes,
        }.get(h5typeid)

    @property
    def enumtypes(self):
        """Return group defined enum types."""
        return Frozen(self._enumtypes)

    @property
    def vltypes(self):
        """Return group defined vlen types."""
        return Frozen(self._vltypes)

    @property
    def cmptypes(self):
        """Return group defined compound types."""
        return Frozen(self._cmptypes)

    @property
    def dims(self):
        return Frozen(self._dimensions)

    @property
    def attrs(self):
        return Attributes(
            self._h5group.attrs,
            self._root._check_valid_netcdf_dtype,
            self._root._h5py,
            format=self._root._format,
        )

    _cls_name = "h5netcdf.Group"

    def _repr_body(self):
        return (
            ["Dimensions:"]
            + [
                "    {}: {}".format(
                    k,
                    (
                        f"Unlimited (current: {self._dimensions[k].size})"
                        if v is None
                        else v
                    ),
                )
                for k, v in self.dimensions.items()
            ]
            + ["Groups:"]
            + [f"    {g}" for g in self.groups]
            + ["Variables:"]
            + [
                f"    {k}: {v.dimensions!r} {v.dtype}"
                for k, v in self.variables.items()
            ]
            + ["Attributes:"]
            + [f"    {k}: {v!r}" for k, v in self.attrs.items()]
        )

    def __repr__(self):
        if self._root._closed:
            return f"<Closed {self._cls_name}>"
        header = f"<{self._cls_name} {self.name!r} ({len(self)} members)>"
        return "\n".join([header] + self._repr_body())

    def resize_dimension(self, dim, size):
        """Resize a dimension to a certain size.

        It will pad with the underlying HDF5 data sets' fill values (usually
        zero) where necessary.
        """
        self._dimensions[dim]._resize(size)

    def create_enumtype(self, datatype, datatype_name, enum_dict):
        """Create EnumType.

        datatype: np.dtype
            A numpy integer dtype object describing the base type for the Enum.
        datatype_name: string
            A Python string containing a description of the Enum data type.
        enum_dict: dict
            A Python dictionary containing the Enum field/value pairs.
        """
        # to correspond with netcdf4-python/netcdf-c we need to create
        # with low level API, to keep enums ordered by value
        # works only for h5py
        if self._root._h5py.__name__ == "h5py":
            _commit_enum_type(self, datatype_name, enum_dict, datatype)
        else:
            et = self._root._h5py.enum_dtype(enum_dict, basetype=datatype)
            self._h5group[datatype_name] = et
        # create enumtype class instance
        enumtype = self._enumtype_cls(self, datatype_name)
        self._enumtypes[datatype_name] = enumtype
        return enumtype

    def create_vltype(self, datatype, datatype_name):
        """Create VLType.

        datatype: np.dtype
            A numpy dtype object describing the base type.
        datatype_name: string
            A Python string containing a description of the VL data type.
        """
        # wrap in numpy dtype first
        datatype = np.dtype(datatype)
        et = self._root._h5py.vlen_dtype(datatype)
        self._h5group[datatype_name] = et
        # create vltype class instance
        vltype = self._vltype_cls(self, datatype_name)
        self._vltypes[datatype_name] = vltype
        return vltype

    def create_cmptype(self, datatype, datatype_name):
        """Create CompoundType.

        datatype: np.dtype
            A numpy dtype object describing the structured type.
        datatype_name: string
            A Python string containing a description of the compound data type.
        """
        # wrap in numpy dtype first
        datatype = np.dtype(datatype)
        if (new_dtype := _string_to_char_array_dtype(datatype)) is not None:
            # "SN" -> ("S1", (N,))
            datatype = new_dtype
        self._h5group[datatype_name] = datatype
        # create compound class instance
        cmptype = self._cmptype_cls(self, datatype_name)
        self._cmptypes[datatype_name] = cmptype
        return cmptype


def _open_pyfive(path, mode, **kwargs):
    import pyfive

    try:
        h5file = pyfive.File(path, mode, **kwargs)
    except Exception:
        raise
    else:
        return h5file


def _open_h5pyd(path, mode, **kwargs):
    if mode != "r":
        kwargs.setdefault("track_order", _get_track_order("h5pyd"))
    if mode == "a":
        mode = "r+"
    h5file = h5pyd.File(path, mode, **kwargs)
    return h5file, (mode != "w")


def _open_h5py(path, mode, **kwargs):
    if mode != "r":
        kwargs.setdefault("track_order", _get_track_order("h5py"))
    try:
        if isinstance(path, str):
            exists = path.startswith(("http", "s3://")) or (
                os.path.exists(path) and mode != "w"
            )
            h5file = h5py.File(path, mode, **kwargs)
            return h5file, exists, True
        elif isinstance(path, h5py.File):
            # already-open file
            return path, (mode in {"r", "r+", "a"}), False
        else:  # file-like object
            h5file = h5py.File(path, mode, **kwargs)
            return h5file, (mode in {"r", "r+", "a"}), True
    except Exception:
        raise


class File(Group):
    def __init__(
        self,
        path,
        mode="r",
        format="NETCDF4",
        invalid_netcdf=False,
        phony_dims=None,
        backend=None,
        **kwargs,
    ):
        """NetCDF4 file constructor.

        Parameters
        ----------
        path: path-like
            Location of the netCDF4 file to be accessed, or an h5py File object,
            or a Python file-like object (which should read/write bytes).

        mode: "r", "r+", "a", "w"
            A valid file access mode. Defaults to "r".

        format: "NETCDF4", "NETCDF4_CLASSIC"
            The format of the file to create. Only relevant when creating a new
            file (mode "w"). Defaults to "NETCDF4".

        invalid_netcdf: bool
            Allow writing netCDF4 with data types and attributes that would
            otherwise not generate netCDF4 files that can be read by other
            applications. See :ref:`invalid netcdf` for more details.

        phony_dims: 'sort', 'access'
            See :ref:`phony dims` for more details.

        backend: 'h5py', 'h5pyd', 'pyfive' or None
            The default backend is h5py (backend=None, or backend='h5py'), but
            for reading data, the pure python pyfive backend is available.

        unsupported_hdf5_features: str
            How h5netcdf handles pyfive's unsupported hdf5_features
            'skip': skip, no warning
            'warn': skip, with warning
            'error' raise an exception

        track_order: bool
            Corresponds to the h5py.File `track_order` parameter. Unless
            specified, the library will choose a default that enhances
            compatibility with netCDF4-c. If h5py version 3.7.0 or greater is
            installed, this parameter will be set to True by default.
            track_order is required to be true to for netCDF4-c libraries to
            append to a file. If an older version of h5py is detected, this
            parameter will be set to False by default to work around a bug in
            h5py limiting the number of attributes for a given variable.
            Ignored for the 'pyfive' backend.

        **kwargs:
            Additional keyword arguments to be passed to the backend
            file constructor, which is ``h5py.File`` for the 'h5py'
            backend (the default), or ``pyfive.File`` for the 'pyfive'
            backend.

        Notes
        -----
        In h5netcdf version 0.12.0 and earlier, order tracking was disabled in
        HDF5 file. As this is a requirement for the current netCDF4 standard,
        it has been enabled without deprecation as of version 0.13.0 (:issue:`128`).

        Datasets created with h5netcdf version 0.12.0 that are opened with
        newer versions of h5netcdf will continue to disable order tracker.

        If an h5py File object is passed in, closing the h5netcdf wrapper will
        not close the h5py File. In other cases, closing the h5netcdf File object
        does close the underlying file.

        """
        self.decode_vlen_strings = kwargs.pop("decode_vlen_strings", None)
        self._close_h5file = True
        self._preexisting_file = True

        try:
            self._backend = _parse_backend(path, mode, backend, **kwargs)
            if self.backend == "pyfive":
                self._unsupported_hdf5_features = kwargs.pop(
                    "unsupported_hdf5_features",
                    os.environ.get("PYFIVE_UNSUPPORTED_FEATURE", "error"),
                )
                self._h5py = pyfive
                # from version 1.2.0 behaviour switched
                # set decoding_strings = True explicitly
                if version.parse(pyfive.__version__) >= version.parse("1.2.0"):
                    self.decode_vlen_strings = (
                        None if "legacy" in self._cls_name else True
                    )
                    kwargs = dict(decode_strings=True)
                self.__h5file = _open_pyfive(path, mode, **kwargs)
            elif self.backend == "h5pyd":
                self._h5py = h5pyd
                self.__h5file, self._preexisting_file = _open_h5pyd(
                    path, mode, **kwargs
                )
            else:  # default h5py
                self._h5py = h5py
                self.__h5file, self._preexisting_file, self._close_h5file = _open_h5py(
                    path, mode, **kwargs
                )

        except Exception:
            self._closed = True
            raise
        else:
            self._closed = False

        if self._preexisting_file:
            format = (
                "NETCDF4_CLASSIC"
                if self._h5file.attrs.get("_nc3_strict")
                else "NETCDF4"
            )

        self._filename = self._h5file.filename
        self._mode = mode
        self._format = format
        self._writable = mode != "r"
        self._root_ref = weakref.ref(self)
        self._h5path = "/"
        self.invalid_netcdf = invalid_netcdf

        # phony dimension handling
        self._phony_dims_mode = phony_dims
        if phony_dims is not None:
            self._phony_dim_count = 0
            if phony_dims not in ["sort", "access"]:
                raise ValueError(
                    f"unknown value {phony_dims!r} for phony_dims\n"
                    "Use phony_dims='sort' for sorted naming, "
                    "phony_dims='access' for per access naming."
                )

        if format not in ["NETCDF4", "NETCDF4_CLASSIC"]:
            raise ValueError(f"unknown format {format!r}")

        # string decoding
        if "legacy" in self._cls_name:
            if self.decode_vlen_strings is not None:
                msg = (
                    "'decode_vlen_strings' keyword argument is not allowed in h5netcdf "
                    "legacy API."
                )
                raise TypeError(msg)
            self.decode_vlen_strings = True
        else:
            if self.decode_vlen_strings is None:
                self.decode_vlen_strings = False

        self._max_dim_id = -1
        # This maps keeps track of all HDF5 datasets corresponding to this group.
        self._all_h5groups = ChainMap(self._h5group)
        super().__init__(self, self._h5path)
        # get maximum dimension id and count of labeled dimensions
        if self._writable:
            self._max_dim_id = self._get_maximum_dimension_id()
        # initialize all groups to detect/create phony dimensions
        # mimics netcdf-c style naming
        if phony_dims == "sort":
            self._determine_phony_dimensions()

    @property
    def _can_resolve_dimensions_by_address(self):
        # the address of a deleted scale may be reused by another object in
        # writable files, and addresses are only available with h5py
        return self._backend == "h5py" and not self._writable

    def _get_maximum_dimension_id(self):
        dimids = []

        def _dimids(name, obj):
            if obj.attrs.get("CLASS", None) == b"DIMENSION_SCALE":
                dimids.append(obj.attrs.get("_Netcdf4Dimid", -1))

        self._h5file.visititems(_dimids)

        return max(dimids) if dimids else -1

    def _determine_phony_dimensions(self):
        def create_phony_dimensions(grp):
            for name in grp.groups:
                create_phony_dimensions(grp[name])

        create_phony_dimensions(self)

    def _check_valid_netcdf_dtype(self, dtype):
        dtype = np.dtype(dtype)

        if dtype == bool:  # noqa
            description = "boolean"
        elif self._h5py.check_dtype(ref=dtype) is not None:
            description = "reference"
        elif (
            dtype in [int, np.int64, np.uint64, np.uint32, np.uint16, np.uint8]
            and self._format == "NETCDF4_CLASSIC"
        ):
            description = f"{dtype} (CLASSIC)"
        else:
            description = None

        if description is not None:
            _invalid_netcdf_feature(
                f"{description} dtypes",
                self.invalid_netcdf,
            )

    @property
    def mode(self):
        return self._h5file.mode

    @property
    def filename(self):
        return self._h5file.filename

    @property
    def parent(self):
        return None

    @property
    def data_model(self):
        return self._format

    @property
    def _root(self):
        return self

    @property
    def backend(self) -> str:
        """The HDF5 backend.

        Returns either "h5py" (the backend is h5py, built on the HDF5
        C library), "h5pyd" (python library for HDF REST API) or
        "pyfive" (the backend is pyfive, which is pure Python).

        """
        return self._backend

    def flush(self):
        if self._writable:
            # only write `_NCProperties` in newly created files
            if not self._preexisting_file and not self.invalid_netcdf:
                _NC_PROPERTIES = (
                    f"version=2,h5netcdf={__version__},"
                    f"hdf5={self._h5py.version.hdf5_version},"
                    f"{self._h5py.__name__}={self._h5py.__version__}"
                )
                if self._format == "NETCDF4_CLASSIC" and self._h5py.__name__ == "h5py":
                    _create_string_attribute(
                        self.attrs._h5attrs._id, "_NCProperties", _NC_PROPERTIES
                    )
                else:
                    self.attrs._h5attrs["_NCProperties"] = np.array(
                        _NC_PROPERTIES,
                        dtype=self._h5py.string_dtype(
                            encoding="ascii", length=len(_NC_PROPERTIES)
                        ),
                    )
                if self._format == "NETCDF4_CLASSIC":
                    self.attrs._h5attrs["_nc3_strict"] = np.array(1, np.int32)

            if self.invalid_netcdf:
                # see https://github.com/h5netcdf/h5netcdf/issues/165
                # warn user if .nc file extension is used for invalid netcdf features
                if os.path.splitext(self.filename)[1] == ".nc":
                    msg = (
                        f"You are writing invalid netcdf features to file "
                        f"`{self.filename}`. The file will thus be not conforming "
                        f"to NetCDF-4 standard and might not be readable by other "
                        f"netcdf tools. Consider using a different extension."
                    )
                    warnings.warn(msg, UserWarning, stacklevel=2)
                # remove _NCProperties if invalid_netcdf if exists
                if "_NCProperties" in self.attrs._h5attrs:
                    del self.attrs._h5attrs["_NCProperties"]
                if "_nc3_strict" in self.attrs._h5attrs:
                    del self.attrs._h5attrs["_nc3_strict"]

    sync = flush

    @property
    def _h5file(self):
        if self._closed:
            raise ValueError(f"I/O operation on {self}: {self._filename!r}")
        return self.__h5file

    def close(self):
        if not self._closed:
            self.flush()
            if self._close_h5file:
                self._h5file.close()
            self.__h5file = None
            self._closed = True

    __del__ = close

    def __enter__(self):
        return self

    def __exit__(self, type, value, traceback):
        self.close()

    _cls_name = "h5netcdf.File"

    def __repr__(self):
        if self._closed:
            return f"<Closed {self._cls_name}>"
        header = (
            f"<{self._cls_name} "
            f"{os.path.basename(self.filename)!r} "
            f"(mode {self.mode}, backend {self.backend})>"
        )
        return "\n".join([header] + self._repr_body())


def _get_default_chunksizes(dimsizes, dtype):
    # This is a modified version of h5py's default chunking heuristic
    # https://github.com/h5py/h5py/blob/aa31f03bef99e5807d1d6381e36233325d944279/h5py/_hl/filters.py#L334-L389
    # (published under BSD-3-Clause, included at licenses/H5PY_LICENSE.txt)
    # See also https://github.com/h5py/h5py/issues/2029 for context.

    CHUNK_BASE = 16 * 1024  # Multiplier by which chunks are adjusted
    CHUNK_MIN = 8 * 1024  # Soft lower limit (8k)
    CHUNK_MAX = 1024 * 1024  # Hard upper limit (1M)

    type_size = np.dtype(dtype).itemsize

    is_unlimited = np.array([x == 0 for x in dimsizes])

    # For unlimited dimensions start with a guess of 1024
    chunks = np.array([x if x != 0 else 1024 for x in dimsizes], dtype="=f8")

    ndims = len(dimsizes)
    if ndims == 0:
        raise ValueError("Chunks not allowed for scalar datasets.")

    if not np.all(np.isfinite(chunks)):
        raise ValueError("Illegal value in chunk tuple")

    # Determine the optimal chunk size in bytes using a PyTables expression.
    # This is kept as a float.
    dset_size = np.prod(chunks[~is_unlimited]) * type_size
    target_size = CHUNK_BASE * (2 ** np.log10(dset_size / (1024 * 1024)))

    if target_size > CHUNK_MAX:
        target_size = CHUNK_MAX
    elif target_size < CHUNK_MIN:
        target_size = CHUNK_MIN

    i = 0
    while True:
        # Repeatedly loop over the axes, dividing them by 2.
        # Start by reducing unlimited axes first.
        # Stop when:
        # 1a. We're smaller than the target chunk size, OR
        # 1b. We're within 50% of the target chunk size, AND
        #  2. The chunk is smaller than the maximum chunk size

        idx = i % ndims

        chunk_bytes = np.prod(chunks) * type_size

        done = (
            chunk_bytes < target_size
            or abs(chunk_bytes - target_size) / target_size < 0.5
        ) and chunk_bytes < CHUNK_MAX

        if done:
            break

        if np.prod(chunks) == 1:
            break  # Element size larger than CHUNK_MAX

        nelem_unlim = np.prod(chunks[is_unlimited])

        if nelem_unlim == 1 or is_unlimited[idx]:
            chunks[idx] = np.ceil(chunks[idx] / 2.0)

        i += 1

    return tuple(int(x) for x in chunks)
