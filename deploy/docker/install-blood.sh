#!/bin/sh
# The compiler and libraries live in the runtime image. Scorer source, models
# and credentials enter only through the checkout bind mount at run time.
set -eu
version=0.0.25
prefix="${BLOOD_INSTALL_DIR:-/opt/blood}"
case "$(uname -m)" in
    x86_64) arch=x86_64 ;;
    arm64|aarch64) arch=arm64 ;;
    *) echo "Unsupported Blood runtime architecture" >&2; exit 1 ;;
esac
base="https://github.com/anomalyco/blood/releases/download/v$version"
file="blood-$version-linux-$arch.tar.gz"
dir="$(mktemp -d)"
trap 'rm -rf "$dir"' EXIT
cd "$dir"
curl --disable --proto '=https' --proto-redir '=https' -fsSL --retry 3 "$base/$file" -o "$file"
if [ "$arch" = x86_64 ]; then
    # Pinned to the same release and SHA-256 as .github/workflows/ci.yml.
    printf '%s  %s\n' '0c5e90877eda2a174500dbe02f37b35b0c5e771a7e60919b3eb42cb517fd7e84' "$file" >checksum
else
    curl --disable --proto '=https' --proto-redir '=https' -fsSL --retry 3 "$base/SHA256SUMS.txt" -o manifest
    awk -v f="$file" '$2==f {print $1"  "f}' manifest >checksum
fi
sha256sum -c checksum
mkdir -p "$prefix"
tar -xzf "$file" -C "$prefix"
test -s "$prefix/std-store/sysroot.k2"
"$prefix/blood" --version
