from Cython.Build import cythonize
from distutils.command.build_ext import build_ext
from setuptools.extension import Extension
from setuptools.dist import Distribution
import numpy

def build():
    include_dirs=[numpy.get_include()]
    extensions = [
        Extension('photonpacket.frameutils.coinc',['photonpacket/frameutils/coinc.pyx'], include_dirs=include_dirs),
        Extension('photonpacket.frameutils.arraysplit',['photonpacket/frameutils/arraysplit.pyx'], include_dirs=include_dirs),
        Extension('photonpacket.frameutils.accum',['photonpacket/frameutils/accum.pyx'], include_dirs=include_dirs),
        Extension('photonpacket.index_raw_file',['photonpacket/index_raw_file.pyx'], include_dirs=include_dirs)
        ]
    
    ext_modules = cythonize(extensions, language_level = "3")
   

    distribution = Distribution({"name": "photonpacket", 
                                 "ext_modules": ext_modules})
    distribution.package_dir = {"photonpacket": "photonpacket"}

    cmd = build_ext(distribution)
    cmd.inplace = 1
    cmd.ensure_finalized()
    cmd.run()

if __name__ == "__main__":
    build()