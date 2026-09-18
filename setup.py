from setuptools import setup, Extension
from Cython.Build import cythonize
import numpy


extensions = [
    Extension(
        "photonpacket.frameutils.coinc",
        ["photonpacket/frameutils/coinc.pyx"],
        include_dirs=[numpy.get_include()],
    ),
    Extension(
        "photonpacket.frameutils.arraysplit",
        ["photonpacket/frameutils/arraysplit.pyx"],
        include_dirs=[numpy.get_include()],
    ),
    Extension(
        "photonpacket.frameutils.accum",
        ["photonpacket/frameutils/accum.pyx"],
        include_dirs=[numpy.get_include()],
    ),
    Extension(
        "photonpacket.index_raw_file",
        ["photonpacket/index_raw_file.pyx"],
        include_dirs=[numpy.get_include()],
    ),
]


setup(
    ext_modules=cythonize(
        extensions,
        language_level=3,
    ),
)
