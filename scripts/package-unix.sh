#!/usr/bin/env bash
# Build the Mac (.dmg) or Linux (.AppImage and .deb) packages into dist/.
# The Windows program is built by scripts/build-windows.ps1.
#
#   scripts/package-unix.sh v5.0.0
#
# Mac needs Xcode's command line tools and cmake. Linux needs the packages
# listed in .github/workflows/packages.yml.
set -euo pipefail
cd "$(dirname "$0")/.."

tag=${1:?usage: package-unix.sh TAG}
version=$(sed -n 's/^version = "\(.*\)".*/\1/p' Cargo.toml | head -1)
downloads=target/downloads
work=target/package
runtime=$work/runtime
jobs=$(getconf _NPROCESSORS_ONLN)
# The oldest macOS the app is built for. bundle() passes the same number.
export MACOSX_DEPLOYMENT_TARGET=13.0

case "$(uname -s)-$(uname -m)" in
  Darwin-arm64)
    system=mac
    openasr=openasr-0.3.0-macos-arm64.tar.gz
    openasr_sha256=e301365869a45a36badf4ad92bf3d79820c597282c6ec6e62ee0a6ce3135cb38 ;;
  Linux-x86_64)
    system=linux
    openasr=openasr-0.3.0-linux-x86_64-vulkan.tar.gz
    openasr_sha256=b89d1550485cb71e3e4de0ff8b4705b9f988a387f8d3ec2e64745be2b6d9fa26 ;;
  *) echo "There is no package for $(uname -s) $(uname -m)." >&2; exit 1 ;;
esac

# fetch NAME SHA256 URL: into $downloads. Upstream can replace a file at the
# same address, so a file that does not match its hash stops the build.
fetch() {
  local file=$downloads/$1
  mkdir -p "$downloads"
  if [ ! -f "$file" ]; then
    curl -fsSL --retry 3 -o "$file.part" "$3"
    mv "$file.part" "$file"
  fi
  if ! echo "$2  $file" | shasum -a 256 -c -; then
    rm -f "$file"
    return 1
  fi
}

sherpa=https://github.com/k2-fsa/sherpa-onnx/releases/download
tinyasr=https://raw.githubusercontent.com/dkaraush/tinyasr/c2e03f26442ab2e4b9e14c3919a85eede2f86d84/models

fetch silero_vad.onnx 9e2449e1087496d8d4caba907f23e0bd3f78d91fa552479bb9c23ac09cbb1fd6 \
  "$sherpa/asr-models/silero_vad.onnx"
# "recongition" is upstream's release tag; do not correct it.
fetch embedding.onnx ce2c5db3fb2c438f1d58de35577c951bc27ea0d41ef74968de4a480a1a59e39b \
  "$sherpa/speaker-recongition-models/wespeaker_en_voxceleb_resnet34_LM.onnx"
fetch cohere-transcribe-2.0-nano-q8_0.oasr 4861ecb52e7f2f1f168579e5269c7ee4bf5a01c680dc486c4a3e4de4f21a8e6d \
  "https://huggingface.co/OpenASR/cohere-transcribe-2.0-nano/resolve/124ca50fe6d50a1e0fb1b678c497456ab5b3d8d5/cohere-transcribe-2.0-nano-q8_0.oasr"
fetch "$openasr" "$openasr_sha256" \
  "https://github.com/QuintinShaw/openasr/releases/download/v0.3.0/$openasr"
fetch ffmpeg-7.1.6.tar.xz d1406dea139dba8b99409d78222272fe25fe30cc5dad7e11c70874f45e4ed17f \
  "https://ffmpeg.org/releases/ffmpeg-7.1.6.tar.xz"

rm -rf "$work"
mkdir -p "$runtime"/{models/diarization,models/live,ffmpeg,openasr} dist

cp "$downloads/silero_vad.onnx" "$runtime/models/"
cp "$downloads/embedding.onnx" "$runtime/models/diarization/"
curl -fsSL --retry 3 "$sherpa/speaker-segmentation-models/sherpa-onnx-pyannote-segmentation-3-0.tar.bz2" |
  tar -xjf - -C "$work"
mv "$work/sherpa-onnx-pyannote-segmentation-3-0/model.onnx" "$runtime/models/diarization/segmentation.onnx"
for file in en-ru-uk.tzf silero_vad.onnx; do
  curl -fsSL --retry 3 "$tinyasr/$file.gz" | gunzip >"$runtime/models/live/$file"
done
(cd "$runtime/models" && shasum -a 256 -c -) <<'SUMS'
220ad67ca923bef2fa91f2390c786097bf305bceb5e261d4af67b38e938e1079  diarization/segmentation.onnx
78ab8bfdf294829dcc804ec9403283bb9ce4e69483ea59812c49ea5934b7ee69  live/en-ru-uk.tzf
f6f4407b41e05e277e7f5cfd9b9ae957b1dfe763c6076a934734c0b448e09b31  live/silero_vad.onnx
SUMS

mkdir "$work/openasr"
tar -xzf "$downloads/$openasr" -C "$work/openasr"
find "$work/openasr" -type f | head -40
cp "$(find "$work/openasr" -type f -name openasr)" "$runtime/openasr/openasr"
cp "$downloads/cohere-transcribe-2.0-nano-q8_0.oasr" "$runtime/openasr/"

# ffmpeg from source: only what reads sound from a file. No network code, no
# GPL parts, and no libraries from the build computer.
ffmpeg_flags=(--disable-network --disable-autodetect --disable-doc --disable-ffplay
  --disable-encoders --enable-encoder=pcm_s16le --disable-muxers --enable-muxer=wav
  --disable-devices --disable-hwaccels --disable-debug)
built=$downloads/ffmpeg-7.1.6-$system
if [ ! -x "$built/ffprobe" ]; then
  tar -xJf "$downloads/ffmpeg-7.1.6.tar.xz" -C "$work"
  (
    cd "$work/ffmpeg-7.1.6"
    ./configure "${ffmpeg_flags[@]}" >configure.log || { tail -20 configure.log ffbuild/config.log; exit 1; }
    make -j"$jobs" ffmpeg ffprobe >make.log 2>&1 || { tail -40 make.log; exit 1; }
  )
  mkdir -p "$built"
  # ffprobe last: its presence marks a complete build.
  cp "$work/ffmpeg-7.1.6/"{ffmpeg,COPYING.LGPLv2.1,LICENSE.md} "$built/"
  cp "$work/ffmpeg-7.1.6/ffprobe" "$built/"
fi
cp "$built/ffmpeg" "$built/ffprobe" "$runtime/ffmpeg/"

cp -R assets licenses LICENSE "$runtime/"
rm "$runtime/assets/EasyScribe.ico" "$runtime"/licenses/{FFmpeg-GPL-3.0,Microsoft-VC-Redistributable}.txt
if [ $system = linux ]; then
  # openasr does not start without these two, and not every PC has them.
  cp -L /usr/lib/x86_64-linux-gnu/{libvulkan.so.1,libgomp.so.1} "$runtime/openasr/"
  patchelf --set-rpath '$ORIGIN' "$runtime/openasr/openasr"
  cp /usr/share/common-licenses/GPL-3 "$runtime/licenses/GPL-3.0.txt"
  cp /usr/share/doc/libgomp1/copyright "$runtime/licenses/libgomp-copyright.txt"
else
  rm "$runtime/licenses/Vulkan-Loader-Apache-2.0.txt"
fi
cp "$built/COPYING.LGPLv2.1" "$runtime/licenses/FFmpeg-LGPL-2.1.txt"
cp "$built/LICENSE.md" "$runtime/licenses/FFmpeg-LICENSE.md"

cargo build --release -p easyscribe --no-default-features --features easyscribe/release-static
# Text-to-speech would link GPL code (espeak-ng) into the program.
sherpa_lib=$(find target/release/build -name libsherpa-onnx-core.a | head -1)
if [ -z "$sherpa_lib" ] || nm "$sherpa_lib" 2>/dev/null | grep espeak_Initialize >/dev/null; then
  echo "sherpa-onnx was not built from source without espeak." >&2
  exit 1
fi

# The packer of the same Rune version as the app.
rune_rev=$(sed -n 's/^rune = .*rev = "\([0-9a-f]*\)".*/\1/p' crates/easyscribe/Cargo.toml)
rune=target/tools/bin/rune
if [ ! -x "$rune" ]; then
  cargo install --quiet --git https://github.com/anomalyco/rune --rev "$rune_rev" \
    --root target/tools --target-dir target/tools/build rune-cli
fi

bundle() {
  "$rune" bundle --manifest-path crates/easyscribe/Cargo.toml --bin-path target/release/easyscribe \
    --name EasyScribe --id io.github.tom1tk.EasyScribe --version "$version" --icon assets/EasyScribe.png \
    --resource "$runtime:runtime" --out-dir "$work/out" "$@"
}
if [ $system = mac ]; then
  bundle --mic="EasyScribe records your microphone when you press Record." \
    --min-macos "$MACOSX_DEPLOYMENT_TARGET" --sign-identity - --format app --format dmg
  mv "$work"/out/*.dmg "dist/EasyScribe-$tag-mac-arm64.dmg"
else
  fetch appimagetool ed4ce84f0d9caff66f50bcca6ff6f35aae54ce8135408b3fa33abfc3cb384eb0 \
    "https://github.com/AppImage/appimagetool/releases/download/1.9.1/appimagetool-x86_64.AppImage"
  fetch appimage-runtime 2fca8b443c92510f1483a883f60061ad09b46b978b2631c807cd873a47ec260d \
    "https://github.com/AppImage/type2-runtime/releases/download/20251108/runtime-x86_64"
  chmod +x "$downloads/appimagetool"
  export APPIMAGE_EXTRACT_AND_RUN=1
  bundle --format deb --format appimage --appimagetool "$PWD/$downloads/appimagetool" \
    --appimage-runtime-file "$PWD/$downloads/appimage-runtime"
  # Rune leaves the folders out of the .deb, and dpkg then refuses it.
  dpkg-deb -R "$work"/out/*.deb "$work/deb"
  dpkg-deb --root-owner-group -Zgzip -b "$work/deb" "dist/EasyScribe-$tag-linux-x64.deb"
  mv "$work"/out/*.AppImage "dist/EasyScribe-$tag-linux-x64.AppImage"
fi
ls -l dist
