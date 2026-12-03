#!/usr/bin/env bash
# Build the standalone FFmpeg executable shipped by Stage.
set -euo pipefail

script_dir="$(cd "$(dirname "$0")" && pwd)"
output="${1:?Usage: bash build_ffmpeg.sh OUTPUT_DIRECTORY [SOURCE_DIRECTORY]}"
source_dir="${2:-$output/sources}"
mkdir -p "$output" "$source_dir"
output="$(cd "$output" && pwd)"
source_dir="$(cd "$source_dir" && pwd)"
build="$(mktemp -d "$output/build.XXXXXXXX")"
prefix="$build/prefix"
mkdir "$prefix"

platform="$(uname -s)"
jobs="${STAGE_FFMPEG_JOBS:-4}"
exe=""
x264_args=(--enable-static --enable-pic --disable-cli --disable-opencl)
ffmpeg_platform_args=()
case "$platform" in
    MINGW*|UCRT*)
        exe=".exe"
        x264_args+=(--host=x86_64-w64-mingw32)
        ffmpeg_platform_args=(--enable-ffnvcodec --enable-nvenc
            --enable-encoder=h264_nvenc,hevc_nvenc,av1_nvenc
            "--extra-ldflags=-static -static-libgcc -static-libstdc++")
        ;;
    Linux)
        ffmpeg_platform_args=(--enable-ffnvcodec --enable-nvenc
            --enable-encoder=h264_nvenc,hevc_nvenc,av1_nvenc)
        ;;
    Darwin)
        export MACOSX_DEPLOYMENT_TARGET="${MACOSX_DEPLOYMENT_TARGET:-11.0}"
        ffmpeg_platform_args=(--enable-videotoolbox
            --enable-encoder=h264_videotoolbox,hevc_videotoolbox,prores_videotoolbox)
        ;;
    *) printf 'Unsupported build platform: %s\n' "$platform" >&2; exit 1 ;;
esac

if command -v sha256sum >/dev/null; then
    digest=(sha256sum)
else
    digest=(shasum -a 256)
fi

while read -r hash file url; do
    if [[ ! -f "$source_dir/$file" ]]; then
        curl --fail --location --retry 3 --output "$source_dir/$file.part" "$url"
        mv "$source_dir/$file.part" "$source_dir/$file"
    fi
    actual="$("${digest[@]}" "$source_dir/$file")"
    if [[ "${actual%% *}" != "$hash" ]]; then
        printf 'SHA-256 mismatch for %s\n' "$file" >&2
        exit 1
    fi
done < "$script_dir/ffmpeg-sources.txt"

unpack() {
    mkdir "$build/$2"
    tar -xf "$source_dir/$1" --strip-components=1 -C "$build/$2"
}
unpack ffmpeg-8.1.3.tar.xz ffmpeg
unpack x264-b35605a.tar.gz x264
unpack x265-4.3.tar.gz x265
unpack libaom-3.15.3.tar.gz aom
unpack nv-codec-headers-12.1.14.0.tar.gz nv-codec-headers

(
    cd "$build/x264"
    ./configure --prefix="$prefix" "${x264_args[@]}"
    make -j "$jobs"
    make install-lib-static
)

# x265's 8-bit API dispatches HDR encoding to the separately compiled 10-bit objects.
x265_args=(-G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$prefix"
    -DCMAKE_INSTALL_LIBDIR=lib -DCMAKE_POLICY_VERSION_MINIMUM=3.5
    -DENABLE_SHARED=OFF -DENABLE_CLI=OFF)
cmake -S "$build/x265/source" -B "$build/x265-10" "${x265_args[@]}" -DHIGH_BIT_DEPTH=ON -DEXPORT_C_API=OFF
cmake --build "$build/x265-10" --parallel "$jobs"
cmake -S "$build/x265/source" -B "$build/x265-8" "${x265_args[@]}" -DLINKED_10BIT=ON
cmake --build "$build/x265-8" --parallel "$jobs"
cmake --install "$build/x265-8"
(
    cd "$build"
    if [[ "$platform" == Darwin ]]; then
        libtool -static -o libx265.a x265-8/libx265.a x265-10/libx265.a
    else
        ar -M <<'MRI'
CREATE libx265.a
ADDLIB x265-8/libx265.a
ADDLIB x265-10/libx265.a
SAVE
END
MRI
    fi
    cp libx265.a "$prefix/lib/libx265.a"
)

cmake -S "$build/aom" -B "$build/aom-build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX="$prefix" -DCMAKE_INSTALL_LIBDIR=lib -DBUILD_SHARED_LIBS=OFF \
    -DENABLE_TESTS=OFF -DENABLE_EXAMPLES=OFF -DENABLE_TOOLS=OFF -DENABLE_DOCS=OFF
cmake --build "$build/aom-build" --parallel "$jobs"
cmake --install "$build/aom-build"

if [[ "$platform" != Darwin ]]; then
    make -C "$build/nv-codec-headers" PREFIX="$prefix" install
fi

(
    cd "$build/ffmpeg"
    export PKG_CONFIG_PATH="$prefix/lib/pkgconfig"
    export PKG_CONFIG_LIBDIR="$prefix/lib/pkgconfig"
    ./configure --disable-autodetect --disable-everything --disable-doc --disable-debug --disable-network \
        --disable-ffplay --disable-ffprobe --enable-gpl --enable-static --disable-shared \
        --enable-libx264 --enable-libx265 --enable-libaom --pkg-config-flags=--static \
        --enable-protocol=file,pipe --enable-demuxer=rawvideo --enable-indev=lavfi \
        --enable-filter=color,scale --enable-muxer=mov,mp4,null \
        --enable-decoder=rawvideo,wrapped_avframe \
        --enable-encoder=libx264,libx265,libaom_av1,prores_ks,wrapped_avframe \
        "${ffmpeg_platform_args[@]}"
    make -j "$jobs" "ffmpeg$exe"
    cp "ffmpeg$exe" "$output/ffmpeg$exe"
    cp COPYING.GPLv2 "$output/COPYING.GPLv2"
)

if [[ "$platform" == Darwin ]]; then
    codesign --force --sign - "$output/ffmpeg"
fi

# Check runtime linkage and the encoders Stage offers on machines without a GPU encoder.
"$output/ffmpeg$exe" -hide_banner -version > "$output/build-info.txt"
"$output/ffmpeg$exe" -hide_banner -loglevel error -f lavfi -i color=s=128x128 \
    -frames:v 1 -c:v libx265 -pix_fmt yuv420p10le -x265-params pools=1 "$build/hevc.mp4"
for encoder in libx264 libaom-av1; do
    "$output/ffmpeg$exe" -hide_banner -loglevel error -f lavfi -i color=s=128x128 \
        -frames:v 1 -c:v "$encoder" "$build/$encoder.mp4"
done
"$output/ffmpeg$exe" -hide_banner -loglevel error -f lavfi -i color=s=128x128 \
    -frames:v 1 -c:v prores_ks -pix_fmt yuv422p10le "$build/prores.mov"
