#!/bin/sh
# Builds the FFmpeg that suite.py compares with, the same version for every device, into target/bench/ffmpeg/<abi>.
#
#   tools/bench/ffmpeg.sh x86_64-linux|arm64-v8a|armeabi-v7a|x86_64-windows
#
# For ARM android/native/build-deps.sh must have run for the same ABI. Windows needs mingw-w64's gcc; barfoo itself is
# then built there against the DLLs, with FFMPEG_DIR.
set -eu
ABI=${1:?usage: ffmpeg.sh x86_64-linux|arm64-v8a|armeabi-v7a|x86_64-windows}
DEPS=${DEPS:-$HOME/Android/barfoo-deps}
WORK=$(cd "$(dirname "$0")/../.." && pwd)/target/bench
OUT=$WORK/ffmpeg/$ABI
SRC=$DEPS/src/$(sed -n 's/^FFMPEG=//p' "$(dirname "$0")/../../android/native/build-deps.sh")
rm -rf "$WORK/ffmpeg-build/$ABI"
mkdir -p "$OUT" "$WORK/ffmpeg-build/$ABI"
cd "$WORK/ffmpeg-build/$ABI"
COMMON="--prefix=/ --disable-programs --disable-doc --disable-network --disable-debug --disable-autodetect
    --disable-encoders --enable-encoder=aac --disable-muxers --enable-muxer=spdif --enable-muxer=flac --enable-muxer=wv
    --enable-muxer=matroska --enable-muxer=mp3 --enable-muxer=ipod --enable-protocol=file
    --disable-hwaccels --disable-indevs --disable-outdevs --disable-filters
    --enable-filter=aresample --enable-filter=anull --enable-filter=abuffer --enable-filter=abuffersink"
STATIC="--disable-shared --enable-static --enable-pic"
case $ABI in
    x86_64-linux) "$SRC/configure" $COMMON $STATIC --enable-libbluray ;;
    x86_64-windows)
        "$SRC/configure" $COMMON --enable-shared --disable-static --arch=x86_64 --target-os=mingw32 \
            --cross-prefix=x86_64-w64-mingw32- --enable-cross-compile --extra-ldflags=-static-libgcc ;;
    *)
        NDK=$(ls -d "$HOME"/Android/ndk/* | sort -V | tail -1)
        PATH=$NDK/toolchains/llvm/prebuilt/linux-x86_64/bin:$PATH
        cp -r "$DEPS/$ABI" "$WORK/ffmpeg/"
        case $ABI in
            arm64-v8a) CC=aarch64-linux-android26-clang; CPU="--arch=aarch64" ;;
            *) CC=armv7a-linux-androideabi26-clang; CPU="--arch=arm --cpu=armv7-a --enable-neon" ;;
        esac
        PKG_CONFIG_LIBDIR=$OUT/lib/pkgconfig PKG_CONFIG_PATH= "$SRC/configure" $COMMON $STATIC --target-os=android $CPU \
            --enable-cross-compile --cc=$CC --cxx=$CC++ --ar=llvm-ar --nm=llvm-nm --ranlib=llvm-ranlib --strip=llvm-strip \
            --enable-libmp3lame --enable-encoder=libmp3lame --enable-libbluray --pkg-config=pkg-config \
            --pkg-config-flags=--static --enable-libsoxr --extra-libs=-lm --extra-cflags="-I$OUT/include" --extra-ldflags="-L$OUT/lib" ;;
esac
make -j"$(nproc)"
rm -f "$OUT"/lib/libav*.so "$OUT"/lib/libsw*.so
make install DESTDIR="$OUT"
