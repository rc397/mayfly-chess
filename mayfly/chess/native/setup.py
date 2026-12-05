import numpy
from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext

# the flags follow the compiler that builds, not the platform name
MSVC_FLAGS = ["/O2", "/fp:precise"]
GCC_FLAGS = ["-O2", "-ffp-contract=off", "-fno-fast-math"]


class BuildExt(build_ext):
    def build_extensions(self):
        flags = MSVC_FLAGS if self.compiler.compiler_type == "msvc" else GCC_FLAGS
        for ext in self.extensions:
            ext.extra_compile_args = list(flags)
        super().build_extensions()


setup(name="mayfly_native", cmdclass={"build_ext": BuildExt}, ext_modules=[
    Extension("mayfly_pick", ["pick.c"]),
    Extension("mayfly_movegen", ["movegen.c"], include_dirs=[numpy.get_include()]),
    Extension("mayfly_walk", ["walk.c"], include_dirs=[numpy.get_include()]),
])
