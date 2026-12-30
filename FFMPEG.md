# What Barfoo uses FFmpeg for

Barfoo links two of FFmpeg's libraries, through [ffmpeg-sys-next](Cargo.toml):

| Library | Used for | Where |
|---|---|---|
| libavcodec | Decoding of lossy formats, encoding of MP3 and AAC | [avcodec.rs](src/avcodec.rs), [lossy.rs](src/lossy.rs) |
| libavutil | Frames, channel layouts and error messages of those | the same, and [speakers.rs](src/speakers.rs) |

No other file knows FFmpeg's types. Everything else is Barfoo's own: opening files and discs, taking containers apart ([src/demux](src/demux/mod.rs)) and
writing them ([src/mux](src/mux/mod.rs)), tags and pictures, all lossless decoders and encoders, resampling, and the bursts for HDMI passthrough.
libavformat, libswresample, libswscale, libavfilter and libavdevice aren't linked. A distribution's libavcodec may load libswresample for its own Opus decoder.

The `ffmpeg` program is only run by tests and benchmarks, `ffprobe` never.

## Decoders

The readers in `src/demux` name a stream's codec as FFmpeg does (`Codec::name`), and `avcodec::Decoder` asks libavcodec for the decoder of that name.

| Codecs | Found in |
|---|---|
| MP3, MP2, MP1, AAC | Files of their own, MP4, Matroska, MPEG transport streams, WAV, WMA; MP2 on DVD-Video too |
| AC-3, E-AC-3 | Files of their own, MP4, Matroska, MPEG transport streams, WAV, WMA, Blu-ray, DVD-Video |
| DTS without a lossless part: core, 96/24, High Resolution, Express | The same, MPEG transport streams, WAV and CDs. Barfoo decodes DTS-HD Master Audio itself |
| Vorbis, Opus | Ogg, Matroska, MP4 |
| Speex | Ogg |
| Musepack 7 and 8 | Files of their own |
| WMA 1, 2, Pro and Voice | WMA, WAV; all but Voice in Matroska |
| A-law, µ-law, ADPCM (Microsoft, IMA, Yamaha, Creative, G.722, G.726, Xbox), SDX2, MACE, GSM, AMR, G.723.1, G.729, TrueSpeech, ATRAC3 and ATRAC3plus, QDesign, Voxware MetaSound, On2 AVC, Siren, Intel Music Coder, Indeo Audio | WAV, W64, AIFF-C, MP4, Matroska and WMA, as each allows |
| SMPTE 302M | MPEG transport streams |

- libavcodec gets packets with times and gives whole frames (`AV_CODEC_FLAG2_SKIP_MANUAL`). Barfoo takes off what comes before the beginning and after the end.
- Opus is decoded by FFmpeg's own decoder on Linux and by libopus in the packages for Windows and Android, in floating point.
- What a stream holds that has no decoder is an error with the codec's name.

## Encoders

[lossy.rs](src/lossy.rs) drives `libmp3lame` and `aac` for the converter and for phones. It hands them planar samples, after its own speaker matrix where the encoder
wants another layout, and [src/mux](src/mux/mod.rs) writes the file: MP3 with its ID3v2 tag and Xing header, AAC as M4A. Without `libmp3lame` in libavcodec there is no MP3.

## Builds

The [list of decoders](tools/ffmpeg-audio.txt) has configure's names. The packages for Windows and Android contain those, the two encoders and what these need,
and nothing else (`--disable-everything`): no demuxers, muxers, protocols, filters, bitstream filters or lossless codecs. The one parser is AC-3's, which its decoder uses.

- A reader that can hand out another codec needs its decoder in the list. Of several decoders for a codec only the one that `avcodec_find_decoder` takes is there: `mp3float` for
  MP3, but `mp1` and `mp2` for the other two.
- **Linux** uses the distribution's libavcodec and libavutil, version 9.1 or later. A new major version needs a new build.
- **Windows**: [setup-deps.ps1](windows/setup-deps.ps1) builds vcpkg's port with these options into `barfoo\` in the vcpkg folder, with LAME 4.1 and libopus. An FFmpeg built with other options is replaced.
- **Android**: [build-deps.sh](android/native/build-deps.sh) builds the same, with LAME 4.1 and libopus inside libavcodec, and [build-engine.sh](android/native/build-engine.sh) puts both libraries beside the engine.
  It needs opus-1.6.1 unpacked under `$DEPS/src`, from [Xiph](https://downloads.xiph.org/releases/opus/opus-1.6.1.tar.gz) (SHA-256 `6ffcb593207be92584df15b32466ed64bbec99109f007c82205f0194572411a1`).
- libbluray is linked by Barfoo, not by FFmpeg.

## The program, for tests

Tests make files with `ffmpeg` and compare with what it decodes. Without it on the PATH some fail and others pass without comparing anything.

- It must be a full build of 9.1 or later: with all lossless codecs, the usual muxers, `lavfi`, LAME and libopus. A distribution's will do.
- On Windows `setup-deps.ps1` builds one from vcpkg's unchanged port into `barfoo-tests\` in the vcpkg folder, unless it is given `-NoTests`. Only `windows\build.ps1 test` looks there:
  the program's own libraries have the names of Barfoo's, and [package.ps1](windows/package.ps1) takes the DLLs that `barfoo.exe` was built with.
- The [comparison of the lossless decoders](src/alac/tests/ffmpeg.rs) gives one run many streams, as starting the program takes longer than decoding them. Packets without a format of their own (ALAC, WMA Lossless, DTS)
  travel in a small Matroska file made there.
- [The benchmark suite](tools/bench/README.md) builds an FFmpeg of its own and calls its decoders in the process, libavformat included.
