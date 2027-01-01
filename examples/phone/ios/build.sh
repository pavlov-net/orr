#!/usr/bin/env bash
# Builds the app for a phone and installs it.
#
# build.sh SPONZA_GLTF [TEAM [PHONE]]
#
# SPONZA_GLTF is Sponza.gltf of the Khronos glTF Sample Assets, TEAM the id of an Apple developer
# team that an account in Xcode belongs to, and PHONE the identifier that Xcode's Devices window
# shows of a connected phone. Signing registers the phone and the app's id with the team. Without
# TEAM it stops before the app is packaged and signed, without PHONE before it is installed. It
# takes Xcode, `rustup target add aarch64-apple-ios`, and what orr itself builds with.
set -euo pipefail

gltf=$(realpath "$1")
team=${2:-}
phone=${3:-}
ios=$(cd "$(dirname "$0")" && pwd)
cd "$ios/../../.."
target=aarch64-apple-ios
out=$PWD/target/phone
export IPHONEOS_DEPLOYMENT_TARGET=27.0

mkdir -p "$out/files"
cargo build --locked --release --target $target -p orr_phone_example
cp "target/$target/release/orr-phone" "$out/files/"
cargo run --locked --release -p xtask -- kernels --variant omm,debug=off \
    --built "target/$target/release/build" --store "$out/files/kernels"
cargo run --locked --release -p orr_cli -- cook "$gltf" --out "$out/files/Sponza.orr"
# More trees than the memory iOS lets an app have holds.
mkdir -p "$out/files/forest"
cargo run --locked --release -p orr_examples --example forest -- --copies 2000000 --split 2500 \
    --pack "$out/files/forest/Forest.orr" --cook-only

[ -n "$team" ] || exit 0
# A team that has no phone registered yet can only sign for one it is given.
destination=generic/platform=iOS
[ -z "$phone" ] || destination="platform=iOS,id=$phone"
# Xcode doesn't sign an app again whose files only its script changed.
rm -rf "$out/xcode"
xcodebuild -project "$ios/OrrSponza.xcodeproj" -scheme OrrSponza -configuration Release \
    -destination "$destination" -derivedDataPath "$out/xcode" -allowProvisioningUpdates \
    -allowProvisioningDeviceRegistration -quiet \
    DEVELOPMENT_TEAM="$team" ORR_APP_FILES="$out/files" build

[ -n "$phone" ] || exit 0
xcrun devicectl device install app --device "$phone" \
    "$out/xcode/Build/Products/Release-iphoneos/OrrSponza.app"
