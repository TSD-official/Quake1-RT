#!/bin/bash
# RTQuake macOS build script (Apple silicon): configures (Ninja, Apple clang) and builds
# into ./build-mac, output in ../.. (the workspace root): rtquake-mac, next to the Windows
# executables.
#
#   build_mac.sh                        the game
#   build_mac.sh -DRTQUAKE_NATIVE=ON    tuned for the processor of this machine (-mcpu=native)
#   build_mac.sh -DRTQUAKE_RT=OFF       without the CPU tracer
#
# Needs Xcode with its Metal toolchain (xcrun metal), CMake 3.20 or newer and Ninja.
set -e
cd "$(dirname "$0")"
ROOT="$(cd ../.. && pwd)"

for tool in cmake ninja xcrun; do
	if ! command -v $tool >/dev/null 2>&1; then
		echo "build_mac: $tool not found on PATH" >&2
		exit 1
	fi
done
if ! xcrun -sdk macosx -f metal >/dev/null 2>&1; then
	echo "build_mac: the Metal compiler is missing (xcodebuild -downloadComponent MetalToolchain)" >&2
	exit 1
fi

cmake -S . -B build-mac -G Ninja -DCMAKE_BUILD_TYPE=Release "$@"
cmake --build build-mac
echo "built $ROOT/rtquake-mac"

# A neural rendering provider for rt_nr is a program of its own that is kept outside this
# repository; where its files are laid over the tree, mac/extras.sh builds it.
if [ -f mac/extras.sh ]; then
	bash mac/extras.sh
fi
