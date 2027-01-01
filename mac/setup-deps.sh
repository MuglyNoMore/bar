#!/bin/bash
# Once before mac/build.sh: GTK and the other libraries from conda-forge, which run from macOS 11 on, and
# libudfread, libbluray and FFmpeg (only the decoders and encoders barfoo uses), built here.
# They go to BARFOO_DEPS, by default /opt/barfoo-deps, for the processor this runs on.
set -euo pipefail
cd "$(dirname "$0")/.."
top=$PWD
deps=${BARFOO_DEPS:-/opt/barfoo-deps}
export MACOSX_DEPLOYMENT_TARGET=11.0
[ -d "$deps" ] || { sudo mkdir -p "$deps"; sudo chown "$(id -u)" "$deps"; }
case $(uname -m) in arm64) conda=osx-arm64 ;; *) conda=osx-64 ;; esac

mkdir -p "$deps/src"
cd "$deps/src"
curl -fsSL "https://micro.mamba.pm/api/micromamba/$conda/latest" | tar xj bin/micromamba
export MAMBA_ROOT_PREFIX=$deps/conda
./bin/micromamba create -y -q -c conda-forge -n barfoo \
    gtk4=4.24.2 glib libglib lame=4.1 libopus libxml2-devel freetype zlib-devel expat \
    pkg-config meson ninja nasm librsvg
env=$deps/conda/envs/barfoo
ln -sfn "$env" "$deps/env"
ln -sfn "$deps/conda/pkgs" "$deps/pkgs"
export PATH=$env/bin:$PATH PKG_CONFIG_PATH=$env/lib/pkgconfig:$env/share/pkgconfig

fetch() { # file, SHA-256, addresses
    local file=$1 sum=$2 url
    shift 2
    for url in "$@"; do
        curl -fsSL --retry 3 -o "$file" "$url" && echo "$sum  $file" | shasum -a 256 -c - && return
    done
    return 1
}
ubuntu=http://archive.ubuntu.com/ubuntu/pool/universe/libu/libudfread
fetch udfread.tar.xz bb477cbd4cfbfc7787d9d05b71ee5e70430f5cfebf1297497f7e83547958050f \
    https://download.videolan.org/pub/videolan/libudfread/libudfread-1.2.0.tar.xz \
    "$ubuntu/libudfread_1.2.0.orig.tar.xz" "${ubuntu/universe/main}/libudfread_1.2.0.orig.tar.xz"
ubuntu=http://archive.ubuntu.com/ubuntu/pool/universe/libb/libbluray
fetch bluray.tar.xz f676408e91a5d321abf8b8d4dfdae36205c297dab5c54c3ec519639025f474a2 \
    https://download.videolan.org/pub/videolan/libbluray/1.5.0/libbluray-1.5.0.tar.xz \
    "$ubuntu/libbluray_1.5.0.orig.tar.xz" "${ubuntu/universe/main}/libbluray_1.5.0.orig.tar.xz"
rm -rf udfread bluray ffmpeg
for p in udfread bluray; do mkdir $p; tar xf $p.tar.xz -C $p --strip-components 1; done
git clone -q --depth 1 -b n9.1 https://github.com/FFmpeg/FFmpeg ffmpeg

# -headerpad: bundle.sh writes other paths into them.
pad=-Wl,-headerpad_max_install_names
export LDFLAGS=$pad
(cd udfread && meson setup b --prefix "$env" --libdir lib --buildtype release -Ddefault_library=static && ninja -C b install)
(cd bluray && meson setup b --prefix "$env" --libdir lib --buildtype release -Ddefault_library=shared \
    -Dbdj_jar=disabled -Denable_tools=false -Dfontconfig=disabled -Dfreetype=enabled -Dlibxml2=enabled && ninja -C b install)
unset LDFLAGS
(cd ffmpeg && ./configure --prefix="$env" --cc=clang --enable-shared --disable-static --disable-programs --disable-doc \
    --disable-avdevice --disable-avfilter --disable-avformat --disable-swresample --disable-swscale --disable-network \
    --disable-debug --disable-autodetect --disable-everything --enable-libopus --enable-libmp3lame \
    --enable-decoder="$(grep . "$top/tools/ffmpeg-audio.txt" | paste -sd, -)" --enable-encoder=aac,libmp3lame \
    --extra-cflags="-I$env/include -mmacosx-version-min=11.0" --extra-ldflags="-L$env/lib $pad -mmacosx-version-min=11.0" \
    && make -j"$(sysctl -n hw.ncpu)" && make install)
