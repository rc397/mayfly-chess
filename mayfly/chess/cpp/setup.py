import sys

from setuptools import Extension, setup

if sys.platform == "win32":
    FLAGS = ["/O2", "/fp:precise", "/std:c++17", "/EHsc"]
else:
    FLAGS = ["-O2", "-ffp-contract=off", "-fno-fast-math", "-std=c++17"]

setup(name="mayfly_cppsearch", ext_modules=[
    Extension("mayfly_cppsearch", ["pyext.cpp", "search2.cpp", "chess_core.cpp"], extra_compile_args=FLAGS),
])
