legacyapi vs new API feature comparison
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

In general both API should be comparable in handling netCDF4 files. The
:ref:`legacyapi <legacyapi>` is more in line with `netCDF4-python`_ , whereas the
:ref:`new API <api>` aligns to `h5py`_. Still, there are some
differences which are outlined in the following table.

.. _netCDF4-python: https://unidata.github.io/netcdf4-python/
.. _h5py: https://www.h5py.org/

.. include:: <isopub.txt>

+---------------------+-------------------------+----------------+------------------+
| feature             | legacyapi               | new api        | type             |
+=====================+=========================+================+==================+
| 1D boolean indexer  | |check|                 | |check|        | Variable/Dataset |
+---------------------+-------------------------+----------------+------------------+
| resize on write     | |check|                 | |cross|        | Dimension        |
|                     |                         |                | Variable/Dataset |
+---------------------+-------------------------+----------------+------------------+
| resize dimension    | only current dimension  | dimension and  | Dimension        |
|                     |                         | all connected  | Variable/Dataset |
|                     |                         | variables      |                  |
+---------------------+-------------------------+----------------+------------------+
| group name          | name only               | full path      | Group            |
+---------------------+-------------------------+----------------+------------------+
| phony_dims          | kwarg                   | kwarg          | Dimension        |
+---------------------+-------------------------+----------------+------------------+
| decode_vlen_strings | |check|                 | kwarg          | Variable/Dataset |
+---------------------+-------------------------+----------------+------------------+
| chunk sizes         | ``h5netcdf``-style      | kwarg          | Variable/Dataset |
+---------------------+-------------------------+----------------+------------------+
| dimension ``.size`` | max size dimension      | size dimension | Dimension        |
|                     | and connected variables |                |                  |
+---------------------+-------------------------+----------------+------------------+
|                     |                         |                | Attribute        |
| valid netcdf        | kwarg                   | kwarg          | Variable/Dataset |
+---------------------+-------------------------+----------------+------------------+
| ``h5py.Empty``      |                         |                |                  |
| string attrs        | ``b""``                 | ``b""``        | Attribute        |
+---------------------+-------------------------+----------------+------------------+
| endian              | |check|                 | |cross|        | Variable/Dataset |
+---------------------+-------------------------+----------------+------------------+
| track order         | |cross|                 | |check|        | File/Group       |
|                     |                         |                | Dataset          |
+---------------------+-------------------------+----------------+------------------+

Numeric attributes read through h5py
------------------------------------

With the h5py backend, h5netcdf stores a numeric scalar attribute and a
one-element numeric sequence as the same on-disk representation, a one-element array. As a result, the original distinction between a scalar and a sequence is lost. When read through h5netcdf, either attributes is returned as scalar. When read directly through h5py, either is returned as an array with shape ``(1,)``. 
This behavior is consistent with how netCDF4-Python and netCDF-C handle one-element numeric attributes.

Zstandard compression with h5py
--------------------------------

With the h5py backend, install and import the optional ``hdf5plugin`` package
to register the Zstandard filter. Instead of passing ``compression="zstd"``,
unpack the filter's ``compression`` and ``compression_opts`` arguments into
``create_variable``:

.. code-block:: python

    import h5netcdf
    import hdf5plugin

    with h5netcdf.File("counts.nc", "w", backend="h5py") as f:
        f.dimensions["x"] = 4
        f.create_variable("counts", ("x",), data=[1, 1, 2, 3], **hdf5plugin.Zstd(clevel=3))

    with h5netcdf.File("counts.nc", "r", backend="h5py") as f:
        counts = f["counts"]
        assert counts.filters()["zstd"]
        assert counts[:].tolist() == [1, 1, 2, 3]

Readers also need the Zstandard filter available to HDF5. In a new Python
process using h5py, import ``hdf5plugin`` before reading the compressed data.
