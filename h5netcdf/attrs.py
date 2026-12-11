from collections import namedtuple
from collections.abc import MutableMapping

import numpy as np

from .utils import _create_string_attribute

_HIDDEN_ATTRS = frozenset(
    [
        "REFERENCE_LIST",
        "CLASS",
        "DIMENSION_LIST",
        "NAME",
        "_Netcdf4Dimid",
        "_Netcdf4Coordinates",
        "_nc3_strict",
        "_NCProperties",
    ]
)

# Local version of h5py.h5t.string_info
_string_info = namedtuple("string_info", ["encoding", "length"])


class Attributes(MutableMapping):
    def __init__(self, h5attrs, check_dtype, h5py_pckg, format="NETCDF4"):
        self._h5attrs = h5attrs
        self._check_dtype = check_dtype
        self._h5py = h5py_pckg
        self._format = format

    def __getitem__(self, key):
        if key in _HIDDEN_ATTRS:
            raise KeyError(key)

        if self._h5py.__name__ == "h5py":
            output = self._h5attrs[key]
            # The stored string type is lost when h5py decodes an attribute,
            # so get the original attribute via the h5py low level api, see
            # https://github.com/h5py/h5py/issues/2045.
            # Skip that second opening when the value shows the type already:
            # numbers need no string handling, and h5py returns str only for
            # variable-length strings.
            if isinstance(output, str) or (
                getattr(output, "dtype", None) is not None
                and output.dtype.kind in "biufc"
            ):
                attr = output
            else:
                attr = self._h5attrs.get_id(key)
        # do similar for h5pyd
        elif self._h5py.__name__ == "h5pyd":
            attr = self._h5attrs._parent.id.db.getAttributeValue(
                self._h5attrs._parent.id.uuid, key
            )
            output = self._h5attrs[key]
        else:
            # pyfive backend
            attr = output = self._h5attrs[key]

        # handle Empty types
        if isinstance(output, self._h5py.Empty):
            # see https://github.com/h5netcdf/h5netcdf/issues/94 for details
            string_info = self._h5py.check_string_dtype(output.dtype)
            if string_info and string_info.length == 1:
                return b""
            # see https://github.com/h5netcdf/h5netcdf/issues/154 for details
            else:
                return np.array([], dtype=attr.dtype)

        # string decoding subtleties
        # vlen strings are already decoded -> only decode fixed length strings
        # see https://github.com/h5netcdf/h5netcdf/issues/116
        # netcdf4-python returns string arrays as lists, we do as well
        if hasattr(attr, "dtype"):
            string_info = self._h5py.check_string_dtype(attr.dtype)
        else:
            # A pyfive attribute could be a str or bytes object, which
            # does not have a dtype, so we can't use the
            # 'check_string_dtype' method in this case.
            if isinstance(attr, str):
                string_info = _string_info("utf-8", None)
            elif isinstance(attr, bytes):
                string_info = _string_info("ascii", None)
            else:
                string_info = None

        if string_info is not None:
            # do not decode "S1"-type char arrays, as they are actually wanted as bytes
            # see https://github.com/Unidata/netcdf4-python/issues/271
            if string_info.length is not None and string_info.length > 1:
                encoding = string_info.encoding
                if np.isscalar(output):
                    output = output.decode(encoding, "surrogateescape")
                else:
                    output = [
                        b.decode(encoding, "surrogateescape") for b in output.flat
                    ]
            else:
                # transform string array to list
                if not np.isscalar(output):
                    output = output.tolist()

        # return item if single element list/array see
        # https://github.com/h5netcdf/h5netcdf/issues/116
        # HDF5 reference scalars are not recognized by np.isscalar,
        # check for arrays and lists instead.
        if isinstance(output, (np.ndarray, list)) and len(output) == 1:
            return output[0]

        return output

    def __setitem__(self, key, value):
        if key in _HIDDEN_ATTRS:
            raise AttributeError(f"cannot write attribute with reserved name {key!r}")
        if hasattr(value, "dtype"):
            dtype = value.dtype
        else:
            dtype = np.asarray(value).dtype

        self._check_dtype(dtype)

        is_plain_string = dtype.kind in {"S", "U"} and dtype.metadata is None
        if (
            is_plain_string  # for simple strings
            and (not isinstance(value, list) and self._format == "NETCDF4_CLASSIC")
            and not isinstance(value, self._h5py.Empty)
            and self._h5py.__name__ == "h5py"
        ):
            # create with low level API to get fixed length strings
            # as netcdf4-python/netcdf-c does
            _create_string_attribute(self._h5attrs._id, key, value)
        # always for CLASSIC mode
        elif self._format == "NETCDF4_CLASSIC":
            self._h5attrs[key] = np.atleast_1d(value)
        else:
            # netcdf4-python/netcdf-c writes non-string scalars as simple dataset
            # converting to 1D
            if np.isscalar(value) and dtype.kind not in {"S", "U"}:
                value = np.atleast_1d(value)
            self._h5attrs[key] = value

    def __delitem__(self, key):
        del self._h5attrs[key]

    def __iter__(self):
        for key in self._h5attrs:
            if key not in _HIDDEN_ATTRS:
                yield key

    def __len__(self):
        hidden_count = sum(1 if attr in self._h5attrs else 0 for attr in _HIDDEN_ATTRS)
        return len(self._h5attrs) - hidden_count

    def __repr__(self):
        return "\n".join([f"{type(self)!r}"] + [f"{k}: {v!r}" for k, v in self.items()])
