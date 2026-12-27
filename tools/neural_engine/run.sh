#!/bin/sh
# Builds and runs the Neural Engine test on a Mac with Xcode 27. Downloads and installs nothing.
#   run.sh NETS OUT        NETS is what nets.py wrote; OUT gets the programs and one text file for each part.
# A part that fails to build or run is noted in OUT and the next part goes on, except after a GPU error.
set -u
here=$(cd "$(dirname "$0")" && pwd)
nets=$1 out=$2
mkdir -p "$out"
part() {
    name=$1; shift
    echo "== $name: $*"
    "$@" > "$out/$name.txt" 2>&1
    code=$?
    tail -n 40 "$out/$name.txt"
    [ $code -eq 0 ] || echo "$name FAILED with $code"
    if grep -q "GPU error" "$out/$name.txt"; then echo "stopped: GPU error"; exit 1; fi
}
build() { part "build-$1" xcrun swiftc -O -swift-version 5 -parse-as-library "$here/common.swift" "$here/$1.swift" -o "$out/$1"; }

sw_vers > "$out/machine.txt"; sysctl -n machdep.cpu.brand_string >> "$out/machine.txt"
build coreml
if [ -x "$out/coreml" ]; then
    part speed "$out/coreml" speed --nets "$nets"
    part frame "$out/coreml" frame --nets "$nets" --only floor,copy_1080,stack_720,unet_s_720,unet_m_720,unet_s_1080
    part frame-unpaced "$out/coreml" frame --nets "$nets" --only unet_s_720 --pace 0
fi
build coreai
[ -x "$out/coreai" ] && part coreai "$out/coreai" --nets "$nets" --only floor,copy_1080,unet_s_720,unet_m_720,unet_s_1080
build mlpass
if [ -x "$out/mlpass" ]; then
    mkdir -p "$out/packages"; cp "$nets/nets.csv" "$out/packages/"
    for net in floor copy_1080 unet_s_720 unet_m_720 unet_s_1080; do
        part "package-$net" xcrun metal-package-builder "$nets/$net.mlpackage" -o "$out/packages/$net.mtlpackage"
    done
    part mlpass "$out/mlpass" --nets "$out/packages" --only floor,copy_1080,unet_s_720,unet_m_720,unet_s_1080
fi
