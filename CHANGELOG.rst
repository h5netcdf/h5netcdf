Change Log
----------

Development version (unreleased):

- Fix reading variables in subgroups that share a name with a parent-group dimension. (:pull:`366`) by `Vinayak Garg <https://github.com/vinayakgarg20>`_
- Fix enum variables ignoring ``data``, compression, chunking and the unlimited size of their dimensions. ``data`` was silently lost, and writing along an unlimited dimension raised ``TypeError``. Create enum type via h5py high-level API. (:issue:`355`) by `prabaljainn <https://github.com/prabaljainn>`_
- Fix legacy API writes to ``[start:]`` on unlimited dimensions that silently dropped a single appended record or raised a broadcast error for a batch. (:issue:`352`) by `Darssal <https://github.com/Darssal>`_
- Allow scalar variables to be created using absolute root paths in ``NETCDF4_CLASSIC`` files, consistently with relative names. (:issue:`358`) by {at}`Harshit-2118`
- Allow assigning a dimensions dict that keeps existing dimensions at the same size while adding new ones. (:issue:`367`) by `lastejhenpames <https://github.com/lastejhenpames>`_

Version 1.9.0 (December 14th, 2026):

- Stop adding ``_Netcdf4Dimid`` to regular variables when they are created. The attribute is now written only for dimension scales, matching `latest netCDF-C behavior <https://github.com/Unidata/netcdf-c/pull/3483>`_. (:pull:`342`) by `Kai Mühlbauer <https://github.com/kmuehlbauer>`_
- Fix legacy API writes with negative indices on unlimited dimensions, which were dropped or written to the wrong record. Legacy scalar writes accept a full slice (``[:]``) and raise ``IndexError`` for integer indices. (:issue:`340`, :pull:`341`) by `Aryan R. Ganjoo <https://github.com/AryanRG>`_
- Improve metadata access performance for read-only files by caching variable and dimension properties, reducing repeated HDF5 lookups when resolving dimension scales, and optimizing attribute reads. (:issue:`195`), (:pull:`326`) by `Martin Raspaud <https://github.com/mraspaud>`_
- Fix writing empty string attributes in ``NETCDF4_CLASSIC`` format, which failed with ``ValueError: Size must be positive``. They are now written like netCDF-C does (size-1 null-terminated string) (:issue:`347`, :pull:`349`) by `Marco Heite <https://github.com/marco8154>`_
- Fix legacy API access to dimensions and variables in groups nested two or more levels deep, which failed with ``KeyError`` or silently read and wrote the same-named object of a top-level group, because the short group name was used as HDF5 path, fix legacy API object names to return basenames for ``BaseObject`` (:issue:`346`, :pull:`348`) by `Marco Heite <https://github.com/marco8154>`_

Version 1.8.3 (November 11th, 2026):

- Fix HDF 1.10 compatibility CI run, which broke with ubuntu-26.04, use GCC 13 in CI (:pull:`336`) by `Kai Mühlbauer <https://github.com/kmuehlbauer>`_
- Fix reading scalar HDF5 object and region reference attributes (:issue:`203`), (:pull:`327`) by `Siyan Zhao <https://github.com/loaff123>`_
- MNT: use hashes for actions in CI, change to PyPI trusted publishing (:pull:`337`) by `Kai Mühlbauer <https://github.com/kmuehlbauer>`_

Version 1.8.2 (October 27th, 2026):

- Fix negative indexing of partially written variables to use the full shared dimension, including unwritten fill values (:pull:`329`) by `Anton Soloviev <https://github.com/antonsoo>`_
- Fix CI issues with xarray nightly tests (add pytz dependency) and h5pyd tests (pin setuptools=81) (:issue:`312`, :pull:`313`) by `Kai Mühlbauer <https://github.com/kmuehlbauer>`_
- FIX CI wrt setup-micromamba v3, update ros3 tests to work with HDF v2 (:pull:`316`) by `Kai Mühlbauer <https://github.com/kmuehlbauer>`_
- Use netcdf4 instead of netCDF4 for conda-based installations (:pull:`318`) by `Kai Mühlbauer <https://github.com/kmuehlbauer>`_
- Add HDF5 V2.2 tests to CI test matrix (:pull:`323`) by `Kai Mühlbauer <https://github.com/kmuehlbauer>`_
- Update h5pyd>=1.0.0, hsds>=1.0.0, fix code and tests, xfail remaining h5pyd/hsds tests with issues reported to h5pyd, update CI (:pull:`328`) by `Kai Mühlbauer <https://github.com/kmuehlbauer>`_
- Update pyfive>=1.2.0, pin pyfive>=1.3.0 in CI, remove pyfive from numpy 1 CI runs, use `decode_strings=True` (:pull:`331`) by `Kai Mühlbauer <https://github.com/kmuehlbauer>`_
- Honor the requested byte order in legacy ``createVariable`` when the NumPy dtype already specifies a byte order (:pull:`330`) by `Anton Soloviev <https://github.com/antonsoo>`_
- Update contributors, add AI disclosure, condense project history (:pull:`332`) by `Kai Mühlbauer <https://github.com/kmuehlbauer>`_

Version 1.8.1 (January 23rd, 2026):

- Add numpy to default dependencies, update install section to highlight backend installation, update error message on missing backend (:issue:`310`, :pull:`311`) by `Kai Mühlbauer <https://github.com/kmuehlbauer>`_

Version 1.8.0 (January 16st, 2026):

- Fix ros3 test (:issue:`295`, :pull:`296`).
  By `Ezequiel Cimadevilla Alvarez <https://github.com/zequihg50>`_
- Update pre-commit.
  By `Kai Mühlbauer <https://github.com/kmuehlbauer>`_
- Fix h5py3 hdf5 1.10 CI run (:pull:`303`).
  By `Kai Mühlbauer <https://github.com/kmuehlbauer>`_
- Support pyfive as an alternative backend (:pull:`273`).
  By `Bryan Lawrence <https://github.com/bnlawrence>`_, `David Hassell
  <https://github.com/davidhassell>`_, `Valeriu Predoi
  <https://github.com/valeriupredoi>`_, `Kai Mühlbauer <https://github.com/kmuehlbauer>`_ and `Stephan Hoyer <https://github.com/shoyer>`_
- Add support for ``filters()`` for ``Variables`` to match netCDF4 python API.
  By `Mark Harfouche <https://github.com/hmaarrfk>`_.

Version 1.7.3 (October 21st, 2025):

- Fix indexing with empty arrays and lists (:pull:`297`).
  By `Kai Mühlbauer <https://github.com/kmuehlbauer>`_

Version 1.7.2 (October 17th, 2025):

- Fix regression where format was requested from group instance instead of _root. Simplify logic to check and raise ``CompatibilityError``. (:issue:`293`, :pull:`294`).
  By `Kai Mühlbauer <https://github.com/kmuehlbauer>`_


Version 1.7.1 (October 16th, 2025):

- Fix regression where attributes with list of strings were written with h5py low-level API instead of high-level API (:issue:`291`, :pull:`292`).
  By `Kai Mühlbauer <https://github.com/kmuehlbauer>`_

Version 1.7.0 (October 15th, 2025):

- Fix unintentional changes in test suite (:pull:`277`).
  By `Kai Mühlbauer <https://github.com/kmuehlbauer>`_
- Create ENUM with low level API to keep order-by-value, add h5dump based tests (:pull:`285`).
  By `Kai Mühlbauer <https://github.com/kmuehlbauer>`_ and `David Huard <https://github.com/huard>`_
- Fix interoperability issues between netcdf4/h5netcdf, namely resizing variables using partial slices, creating string attributes with ``NULLTERM``, proper attachment of ``_Netcdf4Coordinates`` and ``_Netcdf4Dimid`` as well as special string type fillvalues (:pull:`286`).
  By `Kai Mühlbauer <https://github.com/kmuehlbauer>`_ and `David Huard <https://github.com/huard>`_
- Add the `format` argument to `h5netcdf.File` and support for the `NETCDF4_CLASSIC` format (:issue:`280`, :pull:`283`).
  By `David Huard <https://github.com/huard>`_
- Do not return padded arrays for slices larger than variable shape (:issue:`287`, :pull:`288`).
  By `Kai Mühlbauer <https://github.com/kmuehlbauer>`_

Version 1.6.4 (August 5th, 2025):

- Cleanup: pyupgrade --py39-plus (:pull:`272`).
  By `Kurt Schwehr <https://github.com/schwehr>`_
- Add better error messages when operating on a closed file (:issue:`274`, :pull:`275`).
  By `Kai Mühlbauer <https://github.com/kmuehlbauer>`_

Version 1.6.3 (June 30th, 2025):

- fix invalid string format specifier, match raises/warns with messages in test suite,
  remove tests for h5py < 3.7, fix sphinx issue and pr roles in CHANGELOG.rst (:issue:`269`, :pull:`270`).
  By `Kai Mühlbauer <https://github.com/kmuehlbauer>`_

Version 1.6.2 (June 26th, 2025):

- Codespell fixes (:pull:`261`).
  By `Kurt Schwehr <https://github.com/schwehr>`_
- Fix hsds/h5pyd test fixture spinup issues (:pull:`265`).
  By `Kai Mühlbauer <https://github.com/kmuehlbauer>`_
- Fix and add circular referrer tests for Python 3.14 and update CI matrix (:pull:`264`).
  By `Kai Mühlbauer <https://github.com/kmuehlbauer>`_
- Avoid opening h5pyd file to check if there is a preexisting file,
  instead remap mode "a" -> "r+", resort to "w" if file doesn't exist (:issue:`262`, :pull:`266`).
  By `Jonas Grönberg <https://github.com/JonasGronberg>`_ and `Kai Mühlbauer <https://github.com/kmuehlbauer>`_
- Reduce CI time by installing available scientific-python-nightly-wheels and using pip cache (:pull:`267`).
  By `Kai Mühlbauer <https://github.com/kmuehlbauer>`_

Version 1.6.1 (March 7th, 2025):

- Let Variable.chunks return None for scalar variables, independent of what the underlying
  h5ds object returns (:pull:`259`).
  By `Rickard Holmberg <https://github.com/rho-novatron>`_

Version 1.6.0 (March 7th, 2025):

- Allow specifying `h5netcdf.File(driver="h5pyd")` to force the use of h5pyd (:issue:`255`, :pull:`256`).
  By `Rickard Holmberg <https://github.com/rho-novatron>`_
- Add pytest-mypy-plugins for xarray nightly test (:pull:`257`).
  By `Kai Mühlbauer <https://github.com/kmuehlbauer>`_

Version 1.5.0 (January 26th, 2025):

- Update CI to new versions (Python 3.13, 3.14 alpha), remove numpy 1 from h5pyd runs (:pull:`250`).
  By `Kai Mühlbauer <https://github.com/kmuehlbauer>`_
- Update CI and reinstate h5pyd/hsds test runs (:pull:`247`).
  By `John Readey  <https://github.com/jreadey>`_
- Allow ``zlib`` to be used as an alias for ``gzip`` for enhanced compatibility with h5netcdf's API and xarray.
  By `Mark Harfouche <https://github.com/hmaarrfk>`_

Version 1.4.1 (November 13th, 2024):

- Add CI run for hdf5 1.10.6, fix complex tests, fix enum/user type tests (:pull:`244`).
  By `Kai Mühlbauer <https://github.com/kmuehlbauer>`_


Version 1.4.0 (October 7th, 2024):

- Add UserType class, add EnumType (:pull:`229`).
  By `Kai Mühlbauer <https://github.com/kmuehlbauer>`_
- Refactor fillvalue and dtype handling for user types, enhance sanity checks and tests (:pull:`230`).
  By `Kai Mühlbauer <https://github.com/kmuehlbauer>`_
- Add VLType and CompoundType, commit complex compound type to file. Align with nc-complex (:pull:`227`).
  By `Kai Mühlbauer <https://github.com/kmuehlbauer>`_
- Update h5pyd testing.
  By `Kai Mühlbauer <https://github.com/kmuehlbauer>`_
- CI and lint maintenance (:pull:`235`).
  By `Kai Mühlbauer <https://github.com/kmuehlbauer>`_
- Support wrapping an h5py ``File`` object. Closing the h5netcdf file object
  does not close the h5py file (:pull:`238`).
  By `Thomas Kluyver <https://github.com/takluyver>`_
- CI and lint maintenance (format README.rst, use more f-strings, change Python 3.9 to 3.10 in CI) (:pull:`239`).
  By `Kai Mühlbauer <https://github.com/kmuehlbauer>`_

Version 1.3.0 (November 7th, 2023):

- Add ros3 support by checking `driver`-kwarg.
  By `Ezequiel Cimadevilla Alvarez <https://github.com/zequihg50>`_
- Code and CI maintenance.
  By `Mark Harfouche <https://github.com/hmaarrfk>`_ and
  `Kai Mühlbauer <https://github.com/kmuehlbauer>`_.

Version 1.2.0 (June 2nd, 2023):

- Remove h5py2 compatibility code, remove h5py2 CI runs, mention NEP29 as
  upstream dependency support strategy.
  By `Kai Mühlbauer <https://github.com/kmuehlbauer>`_ and
  `Mark Harfouche <https://github.com/hmaarrfk>`_.
- Update to pyproject.toml-only build process, adapt CI, use `ruff` for linting, add .pre-commit-config.yaml.
  By `Kai Mühlbauer <https://github.com/kmuehlbauer>`_.
- Maintenance CI (use setup-micromamba), fix hsds, fix tests, fix license.
  By `Kai Mühlbauer <https://github.com/kmuehlbauer>`_.
- Raise early with h5py-error.
  By `Kai Mühlbauer <https://github.com/kmuehlbauer>`_.
- Add simple test to ensure that the shape is stored in the coordinates.
  By `Mark Harfouche <https://github.com/hmaarrfk>`_.

Version 1.1.0 (November 23rd, 2022):

- Rework adding _FillValue-attribute, add tests.
  By `Kai Mühlbauer <https://github.com/kmuehlbauer>`_.
- Add special add_phony method for creating phony dimensions, add test.
  By `Kai Mühlbauer <https://github.com/kmuehlbauer>`_.
- Rewrite _unlabeled_dimension_mix (labeled/unlabeled), add tests.
  By `Kai Mühlbauer <https://github.com/kmuehlbauer>`_.
- Add default netcdf fillvalues, pad only if necessary, adapt tests.
  By `Kai Mühlbauer <https://github.com/kmuehlbauer>`_.
- Fix regression in padding algorithm, add test.
  By `Kai Mühlbauer <https://github.com/kmuehlbauer>`_.
- Set ``track_order=True`` by default in created files if h5py 3.7.0 or
  greater is detected to help compatibility with netCDF4-c programs.
  By `Mark Harfouche <https://github.com/hmaarrfk>`_.

Version 1.0.2 (August 2nd, 2022):

- Adapt boolean indexing as h5py 3.7.0 started supporting it.
  By `Kai Mühlbauer <https://github.com/kmuehlbauer>`_.
- Fix several tests to work with new h5py 3.7.0.
  By `Mark Harfouche <https://github.com/hmaarrfk>`_ and `Kai Mühlbauer <https://github.com/kmuehlbauer>`_.

Version 1.0.1 (June 27th, 2022):

- Fix failing tests when using netCDF4 4.9.0.
  Reported and patch submitted by `Bas Couwenberg <https://github.com/sebastic>`_.

Version 1.0.0 (March 31st, 2022):

- Add HSDS pytest-fixture, make tests work with h5ypd.
  By `Aleksandar Jelenak <https://github.com/ajelenak>`_.
- Remove `_NCProperties` from existing file if writing invalid netcdf features.
  Warn users if `.nc` file extension is used writing invalid netcdf features.
  By `Kai Mühlbauer <https://github.com/kmuehlbauer>`_.
- Remove deprecated code (eg. remove deprecated code (eg. handling mode,
  chunking_heuristics, decode_vlen_strings), adapt LICENSE/AUTHOR.txt,
  prepare repository for release 1.0.
  By `Kai Mühlbauer <https://github.com/kmuehlbauer>`_.

Version 0.15.0 (March 18th, 2022):

- Add documentation to ``h5netcdf``, merging current available documentation
  available as ``.rst``-files, in the repo-wiki and new API-docs into one document
  using ``sphinx-doc`` and ``sphinx-book-theme``.
  By `Kai Mühlbauer <https://github.com/kmuehlbauer>`_.

Version 0.14.1 (March 2nd, 2022):

- Directly return non-string ``Empty``-type attributes as empty numpy-ndarray.
  By `Kai Mühlbauer <https://github.com/kmuehlbauer>`_.

Version 0.14.0 (February 25, 2022):

- Add ``chunking_heuristic`` keyword and custom heuristic ``chunking_heuristic="h5netcdf"``
  with better handling of unlimited dimensions.
  By `Dion Häfner <https://github.com/dionhaefner>`_.
- Return group name instead of full group path for legacy API.
  By `Kai Mühlbauer <https://github.com/kmuehlbauer>`_.
- Add ``endian`` keyword argument ``legacyapi.Dataset.createVariable``.
  By `Kai Mühlbauer <https://github.com/kmuehlbauer>`_.
- Resize Dimensions when writing to variables (legacy API only), return padded arrays.
  By `Kai Mühlbauer <https://github.com/kmuehlbauer>`_.
- Allow 1D boolean indexers in legacy API.
  By `Kai Mühlbauer <https://github.com/kmuehlbauer>`_.
- Revert order tracking by default to avoid a bug in ``h5py`` (Closes Issue
  #136). By `Mark Harfouche <https://github.com/hmaarrfk>`_.
- Implement Dimension-class.
  By `Kai Mühlbauer <https://github.com/kmuehlbauer>`_.
- Return items from 0-dim and one-element 1-dim array attributes. Return multi-element
  attributes as lists. Return string attributes as Python strings decoded from their respective
  encoding (`utf-8`, `ascii`).
  By `Kai Mühlbauer <https://github.com/kmuehlbauer>`_.

Version 0.13.0 (January 12, 2022):

- Assign dimensions at creation time, instead of at sync/flush (file-close).
  By `Kai Mühlbauer <https://github.com/kmuehlbauer>`_.
- Create/attach dimension scales on the fly, instead of at sync/flush (file-close).
  By `Kai Mühlbauer <https://github.com/kmuehlbauer>`_.
- Ensure order tracking is true for newly created netcdf4 files as required
  by the netcdf4 standard. This enables files created by h5netcdf to be
  appended to by netCDF4 library users (Closes Issue #128).
  By `Mark Harfouche <https://github.com/hmaarrfk>`_.

Version 0.12.0 (December 20, 2021):

- Added ``FutureWarning`` to use ``mode='r'`` as default when opening files.
  By `Ryan Grout <https://github.com/groutr>`_.
- Moved handling of ``_nc4_non_coord_`` to ``h5netcdf.BaseVariable``.
  By `Kai Mühlbauer <https://github.com/kmuehlbauer>`_.
- Write ``_NCProperties`` when overwriting existing files.
  By `Kai Mühlbauer <https://github.com/kmuehlbauer>`_.
- Create/Attach dimension scales on append (``mode="r+"``)
  By `Kai Mühlbauer <https://github.com/kmuehlbauer>`_.
- Create/Attach/Detach dimension scales only if necessary.
  By `Kai Mühlbauer <https://github.com/kmuehlbauer>`_.
- Switch warning into error when using invalid netCDF features.
  By `Kai Mühlbauer <https://github.com/kmuehlbauer>`_.
- Avoid circular references to objects referencing h5py objects.
  By `Tom Augspurger <https://github.com/TomAugspurger>`_.

Version 0.11.0 (April 20, 2021):

- Included ``h5pyd.Dataset`` objects as netCDF variables.
  By `Aleksandar Jelenak <https://github.com/ajelenak>`_.
- Added automatic PyPI upload on creation of github release.
- Moved Changelog to CHANGELOG.rst.
- Updated ``decode_vlen_strings`` ``FutureWarning``.
- Support for ``h5py.Empty`` strings.
  By `Kai Mühlbauer <https://github.com/kmuehlbauer>`_.

Version 0.10.0 (February 11, 2021):

- Replaced ``decode_strings`` with ``decode_vlen_strings``.
  By `Kai Mühlbauer <https://github.com/kmuehlbauer>`_.

Version 0.9.0 (February 7, 2021):

- Special thanks to `Kai Mühlbauer <https://github.com/kmuehlbauer>`_ for
  stepping up as a co-maintainer!
- Support for ``decode_strings``, to restore old behavior with h5py 3.
  By `Kai Mühlbauer <https://github.com/kmuehlbauer>`_.

Version 0.8.1 (July 17, 2020):

- Fix h5py deprecation warning in test suite.

Version 0.8.0 (February 4, 2020):

- Support for reading Datasets with missing dimension scales.
  By `Kai Mühlbauer <https://github.com/kmuehlbauer>`_.
- Fixed a bug where ``Datatype`` objects were treated as ``Datasets``.
- Fixed several issues with upstream deprecations.

Version 0.7.4 (June 1, 2019):

- Fixed a flakey test on Python 2.7 and 3.4.

Version 0.7.3 (May 20, 2019):

- Fixed another bug that could result in reusing dimension IDs, when modifying
  existing files.

Version 0.7.1 (Mar 16, 2019):

- Fixed a bug where h5netcdf could write invalid netCDF files with reused
  dimension IDs when dimensions are written in multiple groups.
  netCDF-C 4.6.2 will crash when reading these files, but you can still read
  these files with older versions of the netcdf library (or h5netcdf).
- Updated to use version 2 of ``_NCProperties`` attribute.

Version 0.7 (Feb 26, 2019):

- Support for reading and writing file-like objects (requires h5py 2.9 or
  newer).
  By `Scott Henderson <https://github.com/scottyhq>`_.

Version 0.6.2 (Aug 19, 2018):

- Fixed a bug that prevented creating variables with the same name as
  previously created dimensions in reopened files.

Version 0.6.1 (Jun 8, 2018):

- Compression with arbitrary filters no longer triggers warnings about invalid
  netCDF files, because this is now
  `supported by netCDF <https://github.com/Unidata/netcdf-c/pull/399>`__.

Version 0.6 (Jun 7, 2018):

- Support for reading and writing data to remote HDF5 files via the HDF5 REST
  API using the ``h5pyd`` package. Any file "path" starting with either
  ``http://``, ``https://``, or ``hdf5://`` will automatically trigger the use
  of this package.
  By `Aleksandar Jelenak <https://github.com/ajelenak>`_.

Version 0.5.1 (Apr 11, 2018):

- Bug fix for files with an unlimited dimension with no associated variables.
  By `Aleksandar Jelenak <https://github.com/ajelenak>`_.

Version 0.5 (Oct 17, 2017):

- Support for creating unlimited dimensions.
  By `Lion Krischer <https://github.com/krischer>`_.

Version 0.4.3 (Oct 10, 2017):

- Fix test suite failure with recent versions of netCDF4-Python.

Version 0.4.2 (Sep 12, 2017):

- Raise ``AttributeError`` rather than ``KeyError`` when attributes are not
  found using the legacy API. This fixes an issue that prevented writing to
  h5netcdf with dask.

Version 0.4.1 (Sep 6, 2017):

- Include tests in source distribution on pypi.

Version 0.4 (Aug 30, 2017):

- Add ``invalid_netcdf`` argument. Warnings are now issued by default when
  writing an invalid NetCDF file. See the "Invalid netCDF files" section of the
  README for full details.

Version 0.3.1 (Sep 2, 2016):

- Fix garbage collection issue.
- Add missing ``.flush()`` method for groups.
- Allow creating dimensions of size 0.

Version 0.3.0 (Aug 7, 2016):

- Datasets are now loaded lazily. This should increase performance when opening
  files with a large number of groups and/or variables.
- Support for writing arrays of variable length unicode strings with
  ``dtype=str`` via the legacy API.
- h5netcdf now writes the ``_NCProperties`` attribute for identifying netCDF4
  files.
