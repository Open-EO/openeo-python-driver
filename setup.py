from setuptools import setup, find_packages

# Load the openeo version info.
#
# Note that we cannot simply import the module, since dependencies listed
# in setup() will very likely not be installed yet when setup.py run.
#
# See:
#   https://packaging.python.org/guides/single-sourcing-package-version

__version__ = None

with open("openeo_driver/_version.py") as fp:
    exec(fp.read())

version = __version__

tests_require = [
    "pytest",
    "pytest-timeout",
    "mock",
    "requests-mock",
    "pylint>=2.5.0",
    "astroid>=2.4.0",
    # openeo_udf (unmaintained) is packaging-wise not compatible with Python 3.12 and up https://github.com/Open-EO/openeo-python-driver/issues/558
    "openeo_udf>=1.0.0rc3; python_version < '3.12'",
    "boto3[s3]>=1.26.17",
    "moto[s3]>=5.0.0",
    "azure-storage-blob>=12.19.0",
    "azure-identity>=1.15.0",
    "time-machine>=2.8.0",
    "netCDF4>=1.5.4",
    "re-assert",  # TODO: drop this dependency in favor of dirty-equals
    "pyarrow>=10.0.0",
    "jsonschema",
    "dirty-equals>=0.6",
]

typing_require = [
    "mypy-boto3-s3",
]

setup(
    name="openeo_driver",
    version=version,
    author="Jeroen Dries",
    author_email="jeroen.dries@vito.be",
    description="Flask based frontend for openEO API implementations in Python.",
    long_description="Flask based frontend for openEO API implementations in Python.",
    url="https://github.com/Open-EO/openeo-python-driver",
    packages=find_packages(include=["openeo_driver*"]),
    include_package_data=True,
    data_files=[
        ("openeo-python-driver-data", ["CHANGELOG.md"]),
    ],
    python_requires=">=3.11",
    tests_require=tests_require,
    install_requires=[
        "flask>=2.0.0",
        "werkzeug>=3.0.3",  # https://github.com/Open-EO/openeo-python-driver/issues/243
        "requests>=2.28.0",
        "openeo>=0.55.0",
        "gunicorn>=20.0.1",
        "numpy>=1.22.0",
        "shapely>=2.0.0",
        "pandas>=1.4.0,<3.0.0",  # DriverVectorCube.from_geojson incompatiblity with pandas 3 https://github.com/Open-EO/openeo-python-driver/issues/459
        "geopandas>=1.0.0",  # 1.0.0 for `bbox` support in `read_parquet` and GeoSeries `bbox` in `read_file`
        "xarray>=0.16.2",
        "flask-cors",
        "pyproj>=2.1.0",
        "python-dateutil",
        "python-json-logger>=3.2.1",
        "deprecated>=1.2.12",
        "attrs>=23.1.0",
        "pyogrio>=0.7.0",
        "reretry~=0.11.8",
        "markdown>3.4",
        "pystac>=1.15.0",
        "antimeridian>=0.3.8",
        "cachetools>=5.0",
    ],
    extras_require={
        "dev": tests_require + typing_require,
        "s3": ["boto3[s3]>=1.26.17", "botocore"],
        "azure": ["azure-storage-blob>=12.19.0", "azure-identity>=1.15.0"],
        "vault": ["hvac>=1.0.2"],
    },
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: Apache Software License",
        "Development Status :: 4 - Beta",
        "Operating System :: OS Independent",
    ],
)
