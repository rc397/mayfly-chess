#!/bin/sh
# run from the engine folder, the one with src/
#   ./build.sh                  any x86-64 cpu with AVX2 and BMI2, 256 wide
#   H=512 ./build.sh            the 512 wide net
#   H=256 KB=4 ./build.sh       king bucket net
#   ARCH=native ./build.sh      tuned to this machine, dont ship that one
#   ARCH=x86-64 ./build.sh      no AVX2, slower plain c++ path
#   VERSION=0.2 ./build.sh      shown in id name, dev if not set
#   DEV=1 ./build.sh            test build, the search switches show up as UCI options
#   STATIC=0 ./build.sh         linux only, link libc from the system
#   NET=some_net.bin ./build.sh that net goes into the binary unless EMBED=0, has to match H and KB
set -e
CXX=${CXX:-g++}
ARCH=${ARCH:-x86-64-v3}
H=${H:-256}
KB=${KB:-1}
OUT=${OUT:-midge}
FLAGS="-O3 -std=c++20 -Wall -DNDEBUG -march=$ARCH -DMIDGE_H=$H -DMIDGE_KB=$KB -pthread"
if [ -n "$VERSION" ]; then FLAGS="$FLAGS -DMIDGE_VERSION=\"$VERSION\""; fi
mkdir -p build
if [ -n "$NET" ] && [ "$EMBED" != "0" ]; then cp "$NET" build/embed_net.bin; FLAGS="$FLAGS -DMIDGE_EMBED"; fi
if [ "$DEV" = "1" ]; then FLAGS="$FLAGS -DMIDGE_DEV"; fi
case "$(uname -s)" in
  MINGW*|MSYS*|CYGWIN*) FLAGS="$FLAGS -static"; EXE=.exe ;;       # one file, no MSYS DLLs needed
  *) if [ "$STATIC" = "0" ]; then FLAGS="$FLAGS -static-libstdc++ -static-libgcc"; else FLAGS="$FLAGS -static"; fi
     EXE= ;;
esac
mkdir -p build
echo "$CXX $FLAGS"
$CXX $FLAGS -o build/$OUT$EXE src/main.cpp
$CXX -O3 -std=c++20 -march=$ARCH -o build/perft$EXE src/perft_main.cpp
if [ -n "$NET" ]; then cp "$NET" build/midge_net.bin; fi
echo "built build/$OUT$EXE (H=$H KB=$KB ARCH=$ARCH VERSION=${VERSION:-dev})"
