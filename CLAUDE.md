# barfoo: notes for Claude

A bit-perfect audio player in Rust: GTK 4 window, daemon, Android app, Windows port.
Write what is the case, without dates or history. Figures are for one thread.

## General rules

- No personal paths, names or devices in code or builds. `./check-personal.sh <files>` checks.
- Release builds with `./build.sh` (arguments go to cargo); a plain `cargo build --release` puts the home
  folder's path into the binary. `./package.sh` makes the archive to give away.
- FFmpeg is linked dynamically: a new major version needs a rebuild. Don't make it static, and don't add heavy
  crates without asking. Use `config::tool` for `curl` and for `ffmpeg` in tests.
- Machine-specific settings live in `~/.config/barfoo/config` ([src/config.rs](src/config.rs)), edited in the Settings
  window ([src/ui/settings.rs](src/ui/settings.rs)), where new options go. `BARFOO_LIBRARY`, `BARFOO_DEVICE`,
  `BARFOO_RENDERER`, `BARFOO_ATMOS`, `BARFOO_THREADED` and `BARFOO_OUTPUT` override them. Everything else is fixed in code.
- Files are read through `vfs::File`, `vfs::read`, `vfs::exists`, never `std::fs`, so that shares work.
- Keep the file headers of ported code and the `COPYING.*` files; all packages include them. `src/dts` and `src/dsdpcm/filter.rs` are LGPL 2.1 or
  later, the rest isn't.

## Speed rules

- It must run on x86-64 with AVX-512 (Zen 4, the development machine), x86-64 with only AVX2 (Zen 2), and 64-bit ARM, large
  cores and small in-order ones. Never `target-cpu=native` in what is given away or timed: CPU-specific code is chosen at run time.
  Only `windows\build-native.ps1` uses it, for the PC it runs on.
- Every fast path has a portable one beside it with the same results, and tests that compare them. Change them together.
  `BARFOO_DST`, `BARFOO_WAVPACK` (PCM only), `BARFOO_MLP`, `BARFOO_DTS` and `BARFOO_RENDER` set to `plain` force
  the portable code.
- 32-bit ARM with NEON (`thumbv7neon-linux-androideabi`) is for devices whose Android is 32-bit only. Its intrinsics aren't stable: `RUSTC_BOOTSTRAP=barfoo`
  is needed for that build alone, and ffmpeg-sys-next's Vulkan stand-in checks a size that only holds in 64 bits. `build-engine.sh` sees to both.
  - [neon.rs](src/flac/neon.rs) has the intrinsics of both kinds of ARM, so FLAC's predictors, DTS, Atmos and part of MLP are the same code. The long
    multiplications there are assembly: the compiler takes `vmull` and `vmlal` apart and is several times slower.
  - Assembly of its own: FLAC's and DTS's Rice codes ([rice32.rs](src/flac/rice32.rs)), CRC-16 where there is `vmull.p64`
    ([arm32.rs](src/flac/crc/arm32.rs)), the headphone filters, DST ([arm32.rs](src/dst/arm32.rs)), WavPack's predictors, codes and hybrid words
    ([arm32.rs](src/wavpack/arm32.rs), [words.rs](src/wavpack/arm32/words.rs)) and both DSD modes ([arm32.rs](src/wavpack/dsd/arm32.rs)). MLP has
    [arm32.rs](src/mlp/arm32.rs), with intrinsics. Encoders, checksums and MD5 are the portable code.
  - Bit readers there load a word for each code: shifting 64 bits takes several instructions.
  - Run its tests with `qemu-arm-static` and small process numbers (`unshare --user --pid --fork`), each run with a `TMPDIR` of its own. FFmpeg's
    own MLP decoder is wrong there in one of `random_streams_as_ffmpeg`'s streams.
- One thread per track in the converter, which runs a track per thread ([src/crew.rs](src/crew.rs) measures how many are fastest, each format against itself). Playback and streaming may use more (see Playback threads).
- No closures with vector instructions in a hot loop unless timed: whether they are inlined changes with unrelated code.
- On ARM ask `core` ([src/flac/cores.rs](src/flac/cores.rs)) which kind of core the thread is on, now and then: `A55`, `A510`, `A715`, `X3` or `Large` for
  all others, as the A76. What suits one kind slows another; `in_order` is true for the first two. Tests of code that differs run in `on_all_cores`. Phones change their clock: compare cycles there, not times.
- What a Cortex-A55 does, measured, for assembly there:
  - Loads of 16 bytes and of register pairs hold up what comes next. Use 8-byte loads, `ld1` for a vector's upper half, and single loads.
  - A store across a multiple of 16 bytes costs 2.5 cycles instead of 1.
  - A loaded value takes 3 cycles to arithmetic, 2 to an address. Shifts by a constant take 2, by a register 1.
  - `madd`, shifts by a register and stores of pairs can't start together, nor can two whole-vector instructions, `ld1` or vector stores.
  - Tables and models foretell a loop's time only roughly. The orders in the `small.rs` files, `ahead.rs`, `rice64.rs` and WavPack's `word!` are the best
    of thousands that ran on one, those in files with `a510` in their names on an A510: changing a line by hand easily costs 10%.
    [tools/order](tools/order/README.md) finds them: change what a loop does there.
- What a Cortex-A510 does, measured:
  - It starts three simple instructions a cycle, one of them a multiplication. A vector load and one of a general register can't start together.
  - Whole vectors load as fast as halves, two a cycle, but across a multiple of 32 bytes cost 2 more. `ld1` into a vector's upper half takes 4 cycles.
  - Vector stores that aren't aligned to 16 bytes cost 4 to 5 cycles.
  - Vector arithmetic takes 3 cycles, sums of products 4. It does two whole vectors a cycle, but one `sqrdmlah`; `sadalp` and `sabal` take two or more.
  - Code for the A55 suits it better than that for large cores.
- On an A715, X3 or A510 SVE's `sdot` of 16 bits into 64 does four times what a `fmla` of `f64` does. Loading a pair that was
  only just stored costs an A715 30 cycles.
- Asking `core` takes a microsecond: once a frame or batch (`core_lately` where that is too often), never for each partition.
- Intel's processors have code of their own where `slow_vpmulld` ([src/flac/cores.rs](src/flac/cores.rs)) says so. What a Broadwell (AVX2, no AVX-512) does, measured:
  - `vpmulld` takes 10 cycles and two steps, `vpmaddwd` and `vpmuldq` 5 and one. Shifts of 32-bit lanes by a vector (`vpsllvd` and the like) are three
    steps, of 64-bit lanes one. Variable blends take the one port for shuffles twice.
  - Loops of more than about 1000 instructions no longer come from its cache of decoded ones, and run at 2.5 a cycle instead of 4.
- `barfoo bench` times all codecs on made-up music, in every build and on every target ([src/bench.rs](src/bench.rs)): `barfoo bench wavpack` only some,
  `--plain` the portable code beside them, `--core n` on that core (phones: a small and a large one), `--seconds n` for each line.
  Compare builds with the usual LTO: without it what isn't assembly is up to twice as slow. On Android run `libbarfoo.so bench` with a `TMPDIR` it can write to.
- The streams it decodes are made by `made.rs` in [src/mlp](src/mlp/made.rs), [src/dts](src/dts/made.rs) and [src/dst](src/dst/made.rs), which the tests share: a change
  there changes the figures.
- All tests pass on a Zen 4 and a Zen 2. On Windows the x86-64 assembly passes its tests with AVX2, but not run there with AVX-512.

## Who decodes what

| Area | barfoo | FFmpeg |
|---|---|---|
| WAV and AIFF | PCM playback, seeking, basic tags ([src/pcm.rs](src/pcm.rs)) | Compressed or unsupported variants, richer tags |
| FLAC | Decoder, encoder, tags ([src/flac](src/flac/mod.rs), [src/flacsrc.rs](src/flacsrc.rs)) | Takes Ogg, Matroska and MP4 apart |
| Ogg | [Tags and pictures](src/tags/ogg.rs) for Vorbis, Opus, Speex and FLAC | Stream probes, packet input, lossy decoding and tag fallback |
| WavPack | Integer PCM, lossless and hybrid, and DSD, both ways. Floating-point decoding. Native [probe](src/wavpack/mod.rs) and [APEv2 tags and covers](src/tags.rs) with Lofty | Fallback probes |
| DSF and DFF | Playback, lossless conversion, seeking and probes ([src/dsdfile.rs](src/dsdfile.rs)). ID3v2 text and pictures via Lofty | Unsupported layouts and tag fallback |
| DST | Decoder, for SACD and DFF ([src/dst.rs](src/dst.rs)) | Only with `BARFOO_FFMPEG_DST`, and beyond 6 channels |
| MLP, TrueHD | Decoder ([src/mlp](src/mlp/mod.rs), [src/mlpsrc.rs](src/mlpsrc.rs)) | Cuts streams into access units |
| Dolby Atmos in TrueHD | Objects, metadata, renderer ([src/mlp/objects.rs](src/mlp/objects.rs), [src/atmos](src/atmos/mod.rs)) | None |
| DTS-HD Master Audio | Decoder ([src/dts](src/dts/mod.rs), [src/dtssrc.rs](src/dtssrc.rs)) | Takes packets out; decodes all other DTS |
| SACD, DVD-Audio, cue sheets | [src/sacd.rs](src/sacd.rs), [src/dvda.rs](src/dvda.rs), [src/cue.rs](src/cue.rs) | None for rate changes |
| DVD-Video | Titles, chapters, streams and LPCM ([src/dvdv.rs](src/dvdv.rs)); refuses CSS | Decodes AC-3, DTS and MPEG |
| Blu-ray | Playlists and chapters, with libbluray ([src/bluray.rs](src/bluray.rs)) | Demuxes |
| DSD to PCM | [96-tap filter](src/dsdpcm/filter.rs), one float sample per DSD byte | None for rate changes |
| Sample rate changes | Direct [libsoxr](src/soxr.rs), linear phase, 28-bit by default | Reference comparisons in tests |
| DSD over DLNA | DSF made on the fly, 3.0 to 5.0 padded to 5.1 ([src/dsdpad.rs](src/dsdpad.rs)) | None |
| MP3 repair, ReplayGain | [src/mp3fix.rs](src/mp3fix.rs), [src/rg.rs](src/rg.rs) | Decodes |
| MP3 and AAC encoding | Prepares planar PCM and drives the encoders ([src/lossy.rs](src/lossy.rs)) | `libmp3lame`, `aac` |
| HDMI passthrough, Linux and Android | [Native IEC 61937 bursts](src/spdif/burst.rs) | Packet input and codec profiles |
| Everything else | | Demuxes and decodes |

- Integer PCM is passed on unchanged, left-justified in i32 ([src/decode.rs](src/decode.rs)). Only lossy formats and DSD are
  converted.
- Adding folders picks up only the extensions in `AUDIO_EXTS` ([src/config.rs](src/config.rs)).

## Speed

How many times as fast barfoo is, on one thread and one core, with up to 10 seconds from the middle of real tracks of up to five albums (Clips) for each
format. This is the baseline: a change that makes any of it slower needs a reason.

- FLAC, WavPack, DST, MLP, TrueHD and DTS-HD decoding are against FFmpeg 9.1's decoders with their assembly, which gave the same samples for every
  clip but one: FFmpeg's 32-bit ARM decoder is wrong for `mlp-24.88.2.6ch-5`. Without MD5; DSD stays DSD.
- Encoding, WavPack with its .wvc and Dolby Atmos have no counterpart in FFmpeg: they are against the first version of barfoo that did them.
- Zen 4 is a Ryzen 7 7800X3D, Zen 2 an Epyc 7K62, Broadwell a Xeon E5-2696 v4 with Windows. X3, A715 and A510 are the cores of a Tensor G3, A76 and A55 those
  of a Snapdragon 860. The last two columns are the 32-bit engine on the same cores.
- [tools/bench/speeds.tsv](tools/bench/speeds.tsv) has the range over the clips and the multiples of real time.
- The skill `benchmark` ([SKILL.md](.claude/skills/benchmark/SKILL.md)) measures and updates all this; only on real music, never on made-up streams.

**FLAC decoding**

| | Clips | Zen 4 | Zen 2 | Broadwell | X3 | A715 | A76 | A510 | A55 | A76, 32-bit | A55, 32-bit |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 16/44.1 1.0 | 3 | 3.4 | 3.2 | 2.6 | 1.6 | 1.7 | 1.7 | 1.5 | 1.9 | 1.3 | 1.4 |
| 16/44.1 2.0 | 5 | 3.5 | 3.2 | 2.1 | 2.7 | 2.2 | 2.1 | 2.4 | 3.1 | 1.6 | 2.5 |
| 16/44.1 4.0 | 5 | 3.4 | 3.1 | 2.1 | 2.8 | 2.3 | 2.2 | 2.3 | 3.0 | 1.5 | 2.6 |
| 16/44.1 5.1 | 5 | 3.2 | 3.2 | 2.1 | 2.4 | 2.0 | 1.9 | 2.3 | 3.1 | 1.4 | 2.5 |
| 16/48 2.0 | 5 | 3.5 | 3.2 | 2.2 | 2.7 | 2.2 | 2.1 | 2.4 | 3.2 | 1.6 | 2.5 |
| 16/48 5.1 | 5 | 3.4 | 3.1 | 2.1 | 2.6 | 2.1 | 2.0 | 2.4 | 3.2 | 1.5 | 2.5 |
| 16/96 2.0 | 5 | 4.0 | 3.1 | 2.3 | 3.0 | 2.6 | 2.5 | 2.5 | 3.2 | 1.7 | 2.6 |
| 16/96 5.1 | 3 | 3.6 | 3.2 | 2.2 | 2.6 | 2.1 | 2.1 | 2.5 | 3.2 | 1.5 | 2.7 |
| 16/192 2.0 | 2 | 3.6 | 2.9 | 2.1 | 2.8 | 2.5 | 2.4 | 2.2 | 2.8 | 1.5 | 2.3 |
| 24/44.1 2.0 | 5 | 2.8 | 2.6 | 2.2 | 2.3 | 2.1 | 2.2 | 2.3 | 2.9 | 1.7 | 2.5 |
| 24/44.1 4.0 | 5 | 2.6 | 2.4 | 2.1 | 2.4 | 2.3 | 2.3 | 2.4 | 3.2 | 1.8 | 2.8 |
| 24/44.1 5.0 | 4 | 2.8 | 2.6 | 2.2 | 2.3 | 2.2 | 2.2 | 2.6 | 3.5 | 1.8 | 3.0 |
| 24/44.1 5.1 | 5 | 2.6 | 2.4 | 2.1 | 2.2 | 2.1 | 2.1 | 2.6 | 3.4 | 1.8 | 2.9 |
| 24/44.1 7.1 | 4 | 2.7 | 2.5 | 2.2 | 2.3 | 2.1 | 2.3 | 2.7 | 3.4 | 1.8 | 2.9 |
| 24/48 2.0 | 5 | 2.7 | 2.5 | 2.2 | 2.3 | 2.2 | 2.1 | 2.3 | 2.8 | 1.7 | 2.5 |
| 24/48 4.0 | 5 | 2.7 | 2.5 | 2.2 | 2.3 | 2.2 | 2.3 | 2.5 | 3.3 | 1.8 | 2.8 |
| 24/48 5.0 | 5 | 3.0 | 2.8 | 2.4 | 2.3 | 2.1 | 2.2 | 2.6 | 3.4 | 1.7 | 2.6 |
| 24/48 5.1 | 5 | 2.7 | 2.5 | 2.2 | 2.2 | 2.1 | 2.2 | 2.6 | 3.3 | 1.7 | 2.7 |
| 24/48 7.1 | 5 | 3.0 | 2.8 | 2.3 | 2.4 | 2.3 | 2.4 | 2.7 | 3.3 | 1.7 | 2.6 |
| 24/88.2 2.0 | 5 | 3.0 | 2.8 | 2.3 | 2.4 | 2.2 | 2.3 | 2.3 | 2.8 | 1.8 | 2.4 |
| 24/88.2 4.0 | 5 | 2.8 | 2.6 | 2.2 | 2.6 | 2.5 | 2.6 | 2.3 | 3.2 | 1.8 | 2.7 |
| 24/88.2 5.0 | 5 | 3.0 | 2.8 | 2.4 | 2.3 | 2.2 | 2.2 | 2.4 | 3.2 | 1.6 | 2.4 |
| 24/88.2 5.1 | 5 | 3.0 | 2.8 | 2.3 | 2.6 | 2.5 | 2.5 | 2.6 | 3.4 | 1.8 | 2.7 |
| 24/96 1.0 | 5 | 2.8 | 2.8 | 2.6 | 2.3 | 2.4 | 1.6 | 1.7 | 2.0 | 1.0 | 1.0 |
| 24/96 2.0 | 5 | 3.0 | 2.8 | 2.2 | 2.4 | 2.2 | 2.3 | 2.2 | 2.7 | 1.7 | 2.3 |
| 24/96 4.0 | 5 | 3.0 | 2.7 | 2.3 | 2.5 | 2.4 | 2.6 | 2.3 | 3.2 | 1.9 | 2.7 |
| 24/96 5.0 | 5 | 3.0 | 2.9 | 2.4 | 2.4 | 2.3 | 2.3 | 2.4 | 3.2 | 1.6 | 2.5 |
| 24/96 5.1 | 5 | 2.9 | 2.7 | 2.2 | 2.4 | 2.3 | 2.3 | 2.5 | 3.3 | 1.7 | 2.6 |
| 24/96 7.1 | 2 | 3.0 | 2.8 | 2.3 | 2.4 | 2.3 | 2.5 | 2.9 | 3.5 | 1.8 | 2.9 |
| 24/176.4 2.0 | 5 | 2.8 | 2.7 | 2.2 | 2.1 | 2.0 | 2.1 | 2.2 | 2.6 | 1.6 | 2.2 |
| 24/176.4 5.1 | 2 | 3.1 | 2.9 | 2.4 | 2.3 | 2.2 | 2.4 | 3.1 | 3.8 | 1.7 | 2.9 |
| 24/192 2.0 | 5 | 3.1 | 2.8 | 2.3 | 2.3 | 2.2 | 2.4 | 2.4 | 3.0 | 1.8 | 2.5 |
| 24/192 4.0 | 5 | 2.9 | 2.7 | 2.3 | 2.5 | 2.3 | 2.4 | 2.7 | 3.6 | 1.9 | 3.0 |
| 24/192 5.1 | 5 | 2.8 | 2.6 | 2.2 | 2.3 | 2.2 | 2.3 | 2.9 | 3.8 | 1.8 | 3.1 |
| 24/352.8 2.0 | 5 | 2.8 | 2.8 | 2.2 | 2.4 | 2.1 | 2.2 | 1.9 | 2.3 | 1.5 | 1.9 |
| 24/352.8 5.1 | 3 | 3.1 | 2.8 | 2.4 | 2.4 | 2.2 | 2.4 | 3.1 | 3.9 | 1.8 | 3.1 |
| 32/44.1 2.0 | 3 | 1.3 | 1.5 | 1.3 | 1.6 | 1.5 | 1.4 | 1.4 | 1.4 | 1.0 | 1.0 |
| 32/48 7.1 | 5 | 3.0 | 2.8 | 2.3 | 2.3 | 2.2 | 2.3 | 2.9 | 3.5 | 1.8 | 2.7 |
| 32/96 5.1 | 2 | 2.9 | 2.7 | 2.3 | 2.3 | 2.2 | 2.4 | 3.0 | 3.8 | 1.8 | 3.0 |

**WavPack decoding**

| | Clips | Zen 4 | Zen 2 | Broadwell | X3 | A715 | A76 | A510 | A55 | A76, 32-bit | A55, 32-bit |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 16/44.1 2.0, fast | 5 | 2.4 | 2.4 | 2.1 | 2.0 | 2.2 | 2.3 | 2.2 | 2.5 | 1.9 | 2.7 |
| 16/44.1 2.0, normal | 5 | 2.6 | 2.6 | 2.4 | 2.1 | 2.2 | 2.3 | 2.5 | 2.7 | 1.8 | 2.7 |
| 16/44.1 2.0, high | 5 | 3.2 | 3.1 | 2.7 | 2.0 | 2.1 | 2.1 | 2.7 | 2.8 | 2.0 | 2.7 |
| 16/44.1 2.0, very high | 5 | 3.6 | 3.4 | 3.0 | 2.0 | 2.0 | 2.1 | 2.8 | 2.9 | 1.9 | 2.7 |
| 24/48 2.0, fast | 5 | 2.3 | 2.4 | 2.1 | 2.0 | 2.1 | 2.2 | 2.1 | 2.5 | 1.9 | 2.6 |
| 24/48 2.0, normal | 5 | 2.6 | 2.6 | 2.4 | 2.1 | 2.2 | 2.2 | 2.5 | 2.7 | 1.9 | 2.7 |
| 24/48 2.0, high | 5 | 3.1 | 3.1 | 2.5 | 2.0 | 2.1 | 2.2 | 2.8 | 2.9 | 2.1 | 2.7 |
| 24/48 2.0, very high | 5 | 3.5 | 3.4 | 2.8 | 1.9 | 2.1 | 2.1 | 2.9 | 3.0 | 2.0 | 2.7 |
| 24/48 5.1, fast | 5 | 1.8 | 1.9 | 1.6 | 1.4 | 1.6 | 1.7 | 1.7 | 2.0 | 1.6 | 1.9 |
| 24/48 5.1, normal | 5 | 2.1 | 2.1 | 1.8 | 1.5 | 1.6 | 1.7 | 1.9 | 2.1 | 1.6 | 2.0 |
| 24/48 5.1, high | 5 | 2.6 | 2.6 | 2.1 | 1.6 | 1.7 | 1.8 | 2.2 | 2.4 | 1.7 | 2.1 |
| 24/48 5.1, very high | 5 | 3.0 | 2.9 | 2.4 | 1.5 | 1.7 | 1.8 | 2.3 | 2.5 | 1.8 | 2.3 |
| 24/88.2 2.0, as found | 4 | 2.6 | 2.7 | 2.4 | 2.1 | 2.2 | 2.3 | 2.4 | 2.7 | 2.0 | 2.7 |
| 24/96 2.0, fast | 5 | 2.3 | 2.4 | 2.1 | 1.9 | 2.0 | 2.2 | 2.1 | 2.5 | 1.9 | 2.6 |
| 24/96 2.0, normal | 5 | 2.6 | 2.6 | 2.4 | 2.1 | 2.2 | 2.2 | 2.5 | 2.7 | 1.9 | 2.7 |
| 24/96 2.0, high | 5 | 3.0 | 3.1 | 2.5 | 2.0 | 2.0 | 2.2 | 2.8 | 2.9 | 2.1 | 2.7 |
| 24/96 2.0, very high | 5 | 3.5 | 3.4 | 2.8 | 1.9 | 2.1 | 2.1 | 2.9 | 3.0 | 2.0 | 2.7 |
| 24/96 5.1, fast | 5 | 1.8 | 1.8 | 1.5 | 1.4 | 1.5 | 1.7 | 1.6 | 1.9 | 1.5 | 1.9 |
| 24/96 5.1, normal | 5 | 2.0 | 2.0 | 1.8 | 1.5 | 1.6 | 1.7 | 1.9 | 2.1 | 1.6 | 2.0 |
| 24/96 5.1, high | 5 | 2.5 | 2.6 | 2.0 | 1.6 | 1.7 | 1.8 | 2.2 | 2.3 | 1.7 | 2.1 |
| 24/96 5.1, very high | 5 | 3.0 | 2.9 | 2.3 | 1.5 | 1.7 | 1.8 | 2.3 | 2.5 | 1.7 | 2.2 |
| 24/192 2.0, fast | 5 | 2.3 | 2.4 | 2.1 | 2.0 | 2.1 | 2.2 | 2.1 | 2.5 | 1.9 | 2.6 |
| 24/192 2.0, normal | 5 | 2.6 | 2.6 | 2.4 | 2.1 | 2.2 | 2.2 | 2.5 | 2.7 | 1.9 | 2.7 |
| 24/192 2.0, high | 5 | 3.1 | 3.2 | 2.5 | 2.0 | 2.1 | 2.2 | 2.8 | 2.9 | 2.1 | 2.7 |
| 24/192 2.0, very high | 5 | 3.5 | 3.4 | 2.8 | 1.9 | 2.1 | 2.1 | 2.9 | 3.0 | 2.0 | 2.7 |
| 24/192 2.0, as found | 1 | 3.6 | 3.5 | 2.9 | 1.9 | 2.1 | 2.1 | 3.0 | 3.0 | 2.0 | 2.8 |
| DSD64 2.0, fast | 5 | 2.6 | 2.7 | 2.4 | 2.1 | 2.0 | 1.8 | 1.4 | 1.4 | 3.9 | 4.4 |
| DSD64 2.0, high | 5 | 5.3 | 5.3 | 4.5 | 2.9 | 2.4 | 2.3 | 1.6 | 1.6 | 2.3 | 2.3 |
| DSD64 2.0, as found | 5 | 4.5 | 4.5 | 3.9 | 2.6 | 2.3 | 2.1 | 1.6 | 1.6 | 2.6 | 2.6 |
| DSD64 5.1, fast | 5 | 2.4 | 2.7 | 2.3 | 1.9 | 1.8 | 1.6 | 1.2 | 1.2 | 3.6 | 3.6 |
| DSD64 5.1, high | 5 | 4.2 | 4.3 | 3.7 | 2.5 | 2.1 | 2.0 | 1.5 | 1.5 | 2.2 | 2.2 |
| DSD128 2.0, fast | 5 | 2.6 | 2.7 | 2.2 | 2.0 | 1.9 | 1.7 | 1.3 | 1.4 | 3.8 | 4.3 |
| DSD128 2.0, high | 5 | 5.4 | 5.4 | 4.5 | 2.9 | 2.4 | 2.3 | 1.7 | 1.7 | 2.4 | 2.3 |
| DSD128 2.0, as found | 1 | 5.1 | 5.2 | 4.4 | 2.8 | 2.3 | 2.2 | 1.6 | 1.6 | 2.3 | 2.3 |
| DSD256 2.0, fast | 5 | 2.5 | 2.9 | 2.5 | 2.1 | 2.0 | 1.8 | 1.4 | 1.4 | 4.0 | 4.4 |
| DSD256 2.0, high | 5 | 5.1 | 5.2 | 4.4 | 2.8 | 2.3 | 2.2 | 1.6 | 1.6 | 2.3 | 2.3 |
| DSD256 2.0, as found | 1 | 5.1 | 5.2 | 4.4 | 2.8 | 2.3 | 2.2 | 1.6 | 1.6 | 2.3 | 2.3 |
| 16/44.1 2.0, hybrid fast | 5 | 2.7 | 2.7 | 2.0 | 2.0 | 2.1 | 2.2 | 3.0 | 3.0 | 1.7 | 2.4 |
| 16/44.1 2.0, hybrid normal | 5 | 2.8 | 2.7 | 2.3 | 2.0 | 2.1 | 2.2 | 3.2 | 3.1 | 1.7 | 2.4 |
| 16/44.1 2.0, hybrid high | 5 | 3.2 | 3.2 | 2.5 | 2.0 | 2.1 | 2.2 | 3.3 | 3.1 | 1.8 | 2.5 |
| 16/44.1 2.0, hybrid very high | 5 | 3.6 | 3.4 | 2.8 | 1.9 | 2.0 | 2.1 | 3.3 | 3.1 | 1.8 | 2.6 |
| 24/96 2.0, hybrid fast | 5 | 3.0 | 3.0 | 2.3 | 1.9 | 2.0 | 2.2 | 3.1 | 3.0 | 1.7 | 2.4 |
| 24/96 2.0, hybrid normal | 5 | 3.1 | 3.2 | 2.5 | 2.0 | 2.1 | 2.2 | 3.3 | 3.1 | 1.7 | 2.5 |
| 24/96 2.0, hybrid high | 5 | 3.3 | 3.6 | 2.6 | 2.0 | 2.1 | 2.2 | 3.4 | 3.2 | 1.9 | 2.6 |
| 24/96 2.0, hybrid very high | 5 | 3.7 | 3.9 | 2.7 | 1.9 | 2.1 | 2.1 | 3.5 | 3.2 | 1.9 | 2.6 |

**DST decoding**

| | Clips | Zen 4 | Zen 2 | Broadwell | X3 | A715 | A76 | A510 | A55 | A76, 32-bit | A55, 32-bit |
|---|---|---|---|---|---|---|---|---|---|---|---|
| DSD64 2.0 | 5 | 7.6 | 5.9 | 4.8 | 2.7 | 2.7 | 3.1 | 2.5 | 2.1 | 3.0 | 3.9 |
| DSD64 5.0 | 5 | 5.7 | 5.0 | 4.2 | 3.0 | 3.3 | 3.1 | 3.4 | 3.2 | 2.8 | 3.9 |
| DSD64 5.1 | 5 | 6.4 | 5.3 | 4.5 | 2.9 | 3.2 | 3.1 | 4.2 | 4.0 | 2.8 | 4.4 |

**MLP decoding**

| | Clips | Zen 4 | Zen 2 | Broadwell | X3 | A715 | A76 | A510 | A55 | A76, 32-bit | A55, 32-bit |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 24/44.1 2.0 | 1 | 3.2 | 3.2 | 3.3 | 4.2 | 4.2 | 4.4 | 2.9 | 4.2 | 2.7 | 2.3 |
| 24/44.1 4.0 | 5 | 3.5 | 3.5 | 3.5 | 4.6 | 4.4 | 4.8 | 2.9 | 3.9 | 2.5 | 2.1 |
| 24/44.1 5.0 | 5 | 2.9 | 2.9 | 2.9 | 3.8 | 3.6 | 4.0 | 2.7 | 3.5 | 2.4 | 2.0 |
| 24/44.1 5.1 | 5 | 3.6 | 3.4 | 3.1 | 4.4 | 4.1 | 3.9 | 2.7 | 3.8 | 2.3 | 1.9 |
| 24/48 4.0 | 5 | 3.3 | 3.3 | 3.3 | 4.4 | 4.2 | 4.5 | 2.9 | 3.8 | 2.6 | 2.1 |
| 24/48 5.0 | 4 | 2.9 | 3.0 | 2.9 | 3.8 | 3.7 | 4.1 | 2.6 | 3.3 | 2.4 | 1.9 |
| 24/48 5.1 | 5 | 3.8 | 3.4 | 3.1 | 4.8 | 4.2 | 3.9 | 2.7 | 3.6 | 2.4 | 1.8 |
| 24/88.2 4.0 | 5 | 3.5 | 3.7 | 3.7 | 4.5 | 4.5 | 4.7 | 3.1 | 4.2 | 2.6 | 2.0 |
| 24/88.2 5.1 | 5 | 4.0 | 3.7 | 3.5 | 5.4 | 4.4 | 4.2 | 2.9 | 4.1 | 2.4 | 1.8 |
| 24/96 2.0 | 3 | 3.6 | 3.6 | 3.6 | 4.6 | 4.6 | 5.3 | 3.3 | 4.6 | 2.7 | 2.3 |
| 24/96 4.0 | 5 | 3.1 | 3.1 | 3.3 | 4.2 | 4.2 | 4.5 | 3.1 | 4.0 | 2.5 | 2.0 |
| 24/96 5.0 | 5 | 3.5 | 3.3 | 3.3 | 4.4 | 4.0 | 4.2 | 2.9 | 3.8 | 2.4 | 1.9 |
| 24/96 5.1 | 5 | 4.0 | 3.7 | 3.5 | 5.3 | 4.4 | 4.2 | 3.0 | 4.1 | 2.4 | 1.9 |
| 24/176.4 2.0 | 4 | 4.8 | 4.3 | 4.1 | 6.0 | 5.6 | 6.2 | 3.8 | 4.8 | 2.7 | 2.1 |
| 24/192 2.0 | 5 | 4.7 | 4.3 | 4.1 | 6.0 | 5.7 | 6.0 | 3.8 | 4.7 | 2.6 | 2.2 |

**TrueHD decoding**

| | Clips | Zen 4 | Zen 2 | Broadwell | X3 | A715 | A76 | A510 | A55 | A76, 32-bit | A55, 32-bit |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 24/48 5.0 | 1 | 3.6 | 3.4 | 3.4 | 4.1 | 4.0 | 4.6 | 3.0 | 4.3 | 2.8 | 2.3 |
| 24/48 5.1 | 5 | 3.5 | 3.4 | 3.4 | 4.5 | 4.4 | 4.6 | 3.1 | 4.2 | 2.6 | 1.9 |
| 24/48 7.1 | 5 | 3.5 | 3.3 | 3.4 | 4.2 | 4.3 | 4.1 | 3.3 | 4.2 | 2.7 | 2.1 |
| 24/96 5.1 | 5 | 3.8 | 3.6 | 3.6 | 4.8 | 4.5 | 4.6 | 3.1 | 4.3 | 2.4 | 1.8 |
| 24/96 7.1 | 1 | 4.3 | 3.9 | 3.8 | 5.7 | 5.0 | 4.4 | 3.7 | 5.2 | 2.8 | 2.2 |

**DTS-HD Master Audio decoding**

| | Clips | Zen 4 | Zen 2 | Broadwell | X3 | A715 | A76 | A510 | A55 | A76, 32-bit | A55, 32-bit |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 16/48 5.1 | 3 | 3.6 | 3.2 | 2.3 | 3.1 | 2.6 | 2.5 | 2.1 | 1.9 | 2.2 | 1.8 |
| 24/48 4.0 | 1 | 3.4 | 3.2 | 2.4 | 3.0 | 2.7 | 2.4 | 2.0 | 1.9 | 2.0 | 1.6 |
| 24/48 5.0 | 1 | 3.5 | 2.9 | 2.2 | 3.0 | 2.5 | 2.3 | 2.0 | 1.8 | 2.0 | 1.7 |
| 24/48 5.1 | 5 | 3.6 | 3.1 | 2.3 | 3.0 | 2.5 | 2.3 | 2.0 | 1.9 | 2.1 | 1.7 |
| 24/48 7.1 | 2 | 3.7 | 3.2 | 2.4 | 3.1 | 2.6 | 2.4 | 2.0 | 1.9 | 2.0 | 1.6 |
| 24/96 2.0 | 2 | 3.4 | 2.8 | 2.1 | 2.9 | 2.2 | 2.3 | 2.0 | 2.0 | 1.8 | 1.5 |
| 24/96 4.0 | 2 | 4.2 | 3.6 | 2.4 | 3.4 | 2.8 | 2.4 | 2.1 | 2.0 | 2.1 | 1.8 |
| 24/96 5.0 | 1 | 3.6 | 3.1 | 2.1 | 2.9 | 2.4 | 2.2 | 1.8 | 1.8 | 1.8 | 1.7 |
| 24/96 5.1 | 5 | 3.8 | 3.4 | 2.3 | 3.4 | 2.7 | 2.4 | 2.0 | 2.0 | 2.2 | 1.8 |
| 24/96 7.1 | 1 | 4.3 | 3.6 | 2.5 | 3.6 | 2.8 | 2.6 | 2.1 | 2.0 | 2.2 | 1.7 |
| 24/192 2.0 | 1 | 4.1 | 3.4 | 2.4 | 2.3 | 1.9 | 2.0 | 1.7 | 1.9 | 2.0 | 1.6 |
| 24/192 4.0 | 5 | 4.6 | 4.0 | 2.7 | 2.6 | 2.2 | 2.0 | 1.8 | 1.9 | 2.4 | 1.9 |
| 24/192 5.1 | 5 | 4.6 | 4.0 | 2.7 | 2.7 | 2.2 | 2.1 | 1.8 | 1.9 | 2.5 | 2.0 |

**FLAC encoding**

| | Clips | Zen 4 | Zen 2 | Broadwell | X3 | A715 | A76 | A510 | A55 | A76, 32-bit | A55, 32-bit |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 16/44.1 2.0, level 0 | 5 | 1.3 | 1.2 | 1.2 | 1.3 | 1.4 | 1.3 | 1.2 | 1.3 | 1.1 | 1.1 |
| 16/44.1 2.0, level 5 | 5 | 1.6 | 1.4 | 1.5 | 1.7 | 1.8 | 1.7 | 1.4 | 1.5 | 1.0 | 1.0 |
| 16/44.1 2.0, level 8 | 5 | 1.5 | 1.4 | 1.5 | 1.7 | 1.6 | 1.9 | 1.7 | 1.7 | 0.9 | 1.0 |
| 24/96 2.0, level 0 | 5 | 1.2 | 1.2 | 1.2 | 1.3 | 1.3 | 1.3 | 1.2 | 1.3 | 1.1 | 1.1 |
| 24/96 2.0, level 5 | 5 | 1.5 | 1.3 | 1.3 | 1.6 | 1.8 | 1.6 | 1.3 | 1.3 | 1.0 | 1.0 |
| 24/96 2.0, level 8 | 5 | 1.4 | 1.3 | 1.3 | 1.9 | 1.9 | 1.6 | 1.9 | 1.3 | 1.0 | 1.0 |
| 24/96 5.1, level 0 | 5 | 1.2 | 1.2 | 1.2 | 1.2 | 1.3 | 1.3 | 1.1 | 1.2 | 1.1 | 1.1 |
| 24/96 5.1, level 5 | 5 | 1.3 | 1.3 | 1.2 | 1.4 | 1.6 | 1.5 | 1.2 | 1.3 | 1.0 | 1.0 |
| 24/96 5.1, level 8 | 5 | 1.4 | 1.3 | 1.3 | 1.7 | 1.8 | 1.5 | 1.8 | 1.3 | 1.0 | 1.0 |
| 24/192 2.0, level 0 | 5 | 1.2 | 1.2 | 1.2 | 1.3 | 1.3 | 1.3 | 1.2 | 1.3 | 1.1 | 1.1 |
| 24/192 2.0, level 5 | 5 | 1.5 | 1.3 | 1.3 | 1.6 | 1.7 | 1.6 | 1.3 | 1.4 | 1.0 | 1.0 |
| 24/192 2.0, level 8 | 5 | 1.4 | 1.4 | 1.3 | 1.8 | 1.8 | 1.5 | 1.7 | 1.3 | 1.0 | 1.0 |

**WavPack encoding**

| | Clips | Zen 4 | Zen 2 | Broadwell | X3 | A715 | A76 | A510 | A55 | A76, 32-bit | A55, 32-bit |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 16/44.1 2.0, fast | 5 | 1.9 | 1.9 | 1.3 | 1.7 | 1.6 | 1.7 | 1.7 | 1.9 | 1.0 | 1.0 |
| 16/44.1 2.0, normal | 5 | 1.8 | 1.7 | 1.2 | 1.5 | 1.4 | 1.6 | 1.5 | 1.8 | 1.0 | 1.0 |
| 16/44.1 2.0, high | 5 | 1.6 | 1.6 | 1.2 | 1.3 | 1.3 | 1.2 | 1.4 | 1.9 | 1.0 | 1.0 |
| 16/44.1 2.0, very high | 5 | 1.5 | 1.5 | 1.2 | 1.6 | 1.5 | 1.5 | 2.6 | 2.4 | 1.0 | 1.0 |
| 16/44.1 2.0, extra | 5 | 1.6 | 1.5 | 1.2 | 1.2 | 1.2 | 1.2 | 1.4 | 1.8 | 1.0 | 1.0 |
| 24/96 2.0, fast | 5 | 1.8 | 1.8 | 1.3 | 1.7 | 1.5 | 1.6 | 1.7 | 1.8 | 1.1 | 1.0 |
| 24/96 2.0, normal | 5 | 1.8 | 1.7 | 1.2 | 1.5 | 1.4 | 1.5 | 1.5 | 1.8 | 1.0 | 1.0 |
| 24/96 2.0, high | 5 | 1.6 | 1.6 | 1.2 | 1.3 | 1.3 | 1.2 | 1.4 | 1.9 | 1.0 | 1.0 |
| 24/96 2.0, very high | 5 | 1.5 | 1.6 | 1.1 | 1.6 | 1.4 | 1.5 | 2.5 | 2.3 | 1.0 | 1.0 |
| 24/96 2.0, extra | 5 | 1.6 | 1.5 | 1.2 | 1.2 | 1.2 | 1.2 | 1.4 | 1.8 | 1.0 | 1.0 |
| 24/96 5.1, fast | 5 | 1.4 | 1.4 | 1.2 | 1.4 | 1.4 | 1.4 | 1.5 | 1.5 | 1.0 | 1.0 |
| 24/96 5.1, normal | 5 | 1.4 | 1.4 | 1.1 | 1.3 | 1.3 | 1.3 | 1.3 | 1.5 | 1.0 | 1.0 |
| 24/96 5.1, high | 5 | 1.3 | 1.4 | 1.1 | 1.2 | 1.2 | 1.1 | 1.2 | 1.6 | 1.0 | 1.0 |
| 24/96 5.1, very high | 5 | 1.3 | 1.3 | 1.1 | 1.4 | 1.3 | 1.5 | 2.5 | 2.1 | 1.0 | 1.0 |
| 24/192 2.0, fast | 5 | 1.8 | 1.8 | 1.3 | 1.7 | 1.5 | 1.6 | 1.7 | 1.9 | 1.1 | 1.0 |
| 24/192 2.0, normal | 5 | 1.8 | 1.8 | 1.2 | 1.5 | 1.4 | 1.5 | 1.5 | 1.8 | 1.0 | 1.0 |
| 24/192 2.0, high | 5 | 1.6 | 1.7 | 1.2 | 1.3 | 1.3 | 1.2 | 1.4 | 1.9 | 1.0 | 1.0 |
| 24/192 2.0, very high | 5 | 1.6 | 1.6 | 1.1 | 1.6 | 1.5 | 1.5 | 2.6 | 2.3 | 1.0 | 1.0 |

**Hybrid WavPack encoding**

| | Clips | Zen 4 | Zen 2 | Broadwell | X3 | A715 | A76 | A510 | A55 | A76, 32-bit | A55, 32-bit |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 16/44.1 2.0, fast | 5 | 2.1 | 2.2 | 1.8 | 1.6 | 1.7 | 1.9 | 2.2 | 2.2 | 1.2 | 1.3 |
| 16/44.1 2.0, normal | 5 | 2.3 | 2.3 | 1.9 | 1.8 | 1.8 | 2.1 | 2.3 | 2.4 | 1.0 | 1.2 |
| 16/44.1 2.0, high | 5 | 2.6 | 2.8 | 2.2 | 1.9 | 1.9 | 2.1 | 2.2 | 2.3 | 0.9 | 0.9 |
| 16/44.1 2.0, very high | 5 | 2.8 | 2.9 | 2.3 | 1.9 | 1.9 | 2.2 | 2.2 | 2.3 | 0.8 | 0.9 |
| 24/96 2.0, fast | 5 | 1.8 | 1.9 | 1.6 | 1.5 | 1.6 | 1.7 | 1.7 | 1.8 | 1.1 | 1.1 |
| 24/96 2.0, normal | 5 | 2.0 | 2.0 | 1.7 | 1.7 | 1.8 | 1.9 | 1.9 | 2.0 | 0.9 | 1.0 |
| 24/96 2.0, high | 5 | 2.4 | 2.6 | 2.0 | 1.8 | 1.9 | 2.1 | 1.9 | 2.1 | 0.8 | 0.8 |
| 24/96 2.0, very high | 5 | 2.6 | 2.8 | 2.2 | 1.9 | 1.9 | 2.1 | 2.0 | 2.2 | 0.7 | 0.8 |
| 16/44.1 2.0, .wv and .wvc, fast | 5 | 2.2 | 2.3 | 1.8 | 1.6 | 1.7 | 1.8 | 1.9 | 1.9 | 1.5 | 1.3 |
| 16/44.1 2.0, .wv and .wvc, normal | 5 | 2.4 | 2.3 | 1.9 | 1.8 | 1.8 | 1.9 | 2.0 | 2.1 | 1.3 | 1.2 |
| 16/44.1 2.0, .wv and .wvc, high | 5 | 2.7 | 2.8 | 2.2 | 1.9 | 1.9 | 2.0 | 2.0 | 2.1 | 1.1 | 1.0 |
| 16/44.1 2.0, .wv and .wvc, very high | 5 | 2.8 | 2.9 | 2.3 | 2.0 | 1.9 | 2.1 | 2.0 | 2.2 | 1.0 | 0.9 |
| 24/96 2.0, .wv and .wvc, fast | 5 | 1.9 | 2.0 | 1.6 | 1.6 | 1.6 | 1.7 | 1.5 | 1.7 | 1.1 | 1.0 |
| 24/96 2.0, .wv and .wvc, normal | 5 | 2.1 | 2.1 | 1.7 | 1.7 | 1.8 | 1.9 | 1.8 | 1.9 | 1.0 | 1.0 |
| 24/96 2.0, .wv and .wvc, high | 5 | 2.4 | 2.5 | 2.0 | 1.9 | 1.9 | 2.0 | 1.8 | 2.0 | 0.8 | 0.8 |
| 24/96 2.0, .wv and .wvc, very high | 5 | 2.6 | 2.7 | 2.2 | 1.9 | 1.9 | 2.0 | 1.9 | 2.1 | 0.7 | 0.8 |

**DSD in WavPack, encoding**

| | Clips | Zen 4 | Zen 2 | Broadwell | X3 | A715 | A76 | A510 | A55 | A76, 32-bit | A55, 32-bit |
|---|---|---|---|---|---|---|---|---|---|---|---|
| DSD64 2.0, high | 5 | 2.1 | 2.1 | 1.9 | 1.4 | 1.5 | 1.7 | 1.2 | 1.6 | 0.9 | 0.9 |
| DSD64 2.0, fast | 5 | 1.6 | 1.7 | 1.7 | 1.5 | 1.4 | 1.3 | 1.3 | 1.4 | 0.8 | 0.8 |
| DSD64 5.1, high | 5 | 1.9 | 1.9 | 1.6 | 1.4 | 1.4 | 1.5 | 1.2 | 1.5 | 0.9 | 1.0 |
| DSD64 5.1, fast | 5 | 1.5 | 1.7 | 1.5 | 1.4 | 1.4 | 1.3 | 1.3 | 1.4 | 0.9 | 0.8 |

**Hybrid WavPack with its .wvc, decoding**

| | Clips | Zen 4 | Zen 2 | Broadwell | X3 | A715 | A76 | A510 | A55 | A76, 32-bit | A55, 32-bit |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 16/44.1 2.0, fast | 5 | 1.8 | 1.9 | 1.6 | 1.6 | 1.6 | 1.6 | 1.7 | 1.8 | 1.6 | 1.9 |
| 16/44.1 2.0, normal | 5 | 1.8 | 1.8 | 1.5 | 1.5 | 1.5 | 1.5 | 1.7 | 1.7 | 1.6 | 1.9 |
| 16/44.1 2.0, high | 5 | 1.7 | 1.7 | 1.5 | 1.4 | 1.4 | 1.5 | 1.7 | 1.7 | 1.6 | 1.9 |
| 16/44.1 2.0, very high | 5 | 1.7 | 1.7 | 1.5 | 1.3 | 1.4 | 1.4 | 1.7 | 1.6 | 1.7 | 2.0 |
| 24/96 2.0, fast | 5 | 1.8 | 1.9 | 1.6 | 1.5 | 1.5 | 1.6 | 1.7 | 1.7 | 1.6 | 1.9 |
| 24/96 2.0, normal | 5 | 1.7 | 1.8 | 1.5 | 1.5 | 1.5 | 1.5 | 1.7 | 1.7 | 1.6 | 1.9 |
| 24/96 2.0, high | 5 | 1.7 | 1.7 | 1.5 | 1.3 | 1.4 | 1.5 | 1.7 | 1.6 | 1.6 | 1.9 |
| 24/96 2.0, very high | 5 | 1.6 | 1.7 | 1.4 | 1.3 | 1.3 | 1.4 | 1.7 | 1.6 | 1.7 | 2.0 |

**Dolby Atmos, decoding and rendering**

| | Clips | Zen 4 | Zen 2 | Broadwell | X3 | A715 | A76 | A510 | A55 | A76, 32-bit | A55, 32-bit |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 7.1.4 | 5 | 3.3 | 3.0 | 2.8 | 1.9 | 2.0 | 2.5 | 2.3 | 2.4 | 3.5 | 3.0 |
| headphones | 5 | 4.3 | 4.3 | 3.8 | 3.3 | 3.2 | 3.9 | 5.0 | 4.9 | 9.6 | 10.4 |

## Playback threads ([src/ahead.rs](src/ahead.rs), [src/spread.rs](src/spread.rs))

- The engine reads from `Ahead`: a thread that decodes up to 3 s ahead of the output. Once it is at the end the next track is opened (`prepare_next`), as
  that can take longer than the device's buffer lasts.
  `next` and `seek` wait for it. A seek must work after the end was decoded, as that is still to be heard.
- Heavy work is shared out over up to four threads by `spread`, only where `Decoder::spread` or `DsfStream::spread` was called: by the engine and
  the media server. The converter lends spare threads to DST tracks only (`spread::lend`, `DstFrames::share`), also where AVX2 does eight frames at once. What comes out must be the same with any number: `threads_change_nothing`, `dsd_threads_change_nothing`.
- The setting `threaded` (Settings > DSD, the app's Player settings, `BARFOO_THREADED=off`) keeps that work on one thread: `spread::threads` is then 1.
  On is the default. The thread that decodes ahead stays.
- Settings > Resampling selects an optional local PCM target (`resample_rate`), whether lower rates pass through
  (`resample_keep_lower`, on by default) and SoX precision for local PCM and DSD (`resample_precision`).
  The converter remembers its own SoX precision in `convert.precision` and uses it for PCM and DSD.
  Check for DTS in PCM before resampling. Keep raw DTS and IEC 61937 passthrough intact.
- DSD is resampled once, from the DSD filter's rate (an eighth of DSD's) to that of the output: 176.4 kHz, the setting `dsd_rate` (Settings > DSD; only
  `Stream::open`, so not DLNA or phones), or what the converter was asked for (`Decoder::open_dsd_at`, with 32 bits).
- DSD to PCM ([src/dsdpcm.rs](src/dsdpcm.rs)) has a native filter and a resampler for each channel, whatever the number of threads. With more channels
  than threads the stretch is cut into parts, so that no thread is idle.
- Where DSD is unpacked first, the next stretch is while the one before is converted (`convert_dsd`), as neither can use all threads all the time.
- DST frames and WavPack's DSD blocks are unpacked on several threads too; DST not where AVX2 does eight frames at once. After a seek WavPack
  begins with one thread's worth, so that sound comes soon.
- Everything else is decoded on the one thread.

## FLAC ([src/flac](src/flac/mod.rs))

| Part | Rust, all processors | x86-64 | ARM |
|---|---|---|---|
| MD5 | Hashing put off, so that it can go with other work (`md5::Deferred`) | Assembly | Assembly |
| MD5 together with | | Autocorrelation, fixed predictors' estimate and residual | Autocorrelation on large cores, up to 9 lags |
| `barfoo verify` | Eight files open at once | Hashed together, AVX2 or AVX-512VL | One by one |
| Autocorrelation and predictors | Pairs of channels | Left, right, mid and side together, AVX2 | Two and two, NEON |
| Residuals and partition sums | Input's range checked in one pass | AVX2, sums made with 16-bit residuals; AVX-512 VNNI for 24-bit | NEON |
| Fixed predictors' estimate | | AVX2, AVX-512 | NEON |
| Rice writer | Appends in groups | Assembly, two or four symbols at a time | Assembly, the next group prepared meanwhile |
| Rice reader | One bounds test a group | Compiled for AVX2, BMI and MOVBE | Assembly on small cores ([rice64.rs](src/flac/rice64.rs)), portable on large |
| 24-bit residuals | In `f64` | See above | SVE where there is some, up to order 12 ([sve.rs](src/flac/encoder/sve.rs)); samples put side by side once for all predictors |
| Channels side by side | Plain loops | AVX2, eight rows at once with 3 to 8 channels | NEON, two channels |
| Undoing predictions | Plain loops | AVX2, two or four channels at once; AVX-512 for high orders in 24-bit | NEON, two channels |
| CRC-16 | Tables | Carry-less multiplication | PMULL |

- A port of libFLAC 1.5. Never use FFmpeg's FLAC codec, libFLAC, `flac` or `metaflac`.
- Seeks are exact to the sample. The first block's format counts, not the stream info's. A stream cut from a longer one keeps
  its frame numbers, so positions count from the first frame (`Flac::first`).
- `barfoo verify <files>` checks FLAC and WavPack against their MD5s.
- Time the encoder with `Encoder::new_seekable`: `Encoder::new` makes no MD5.
- No gain, don't add: AVX-512 MD5 for one stream, hand-written assembly for the LPC restore loop, VNNI for 16-bit residuals, loading
  a group ahead in ARM's Rice reader in Rust, MD5 woven into ARM's four-channel autocorrelation.

## WavPack ([src/wavpack](src/wavpack/mod.rs))

| Part | Rust, all processors | x86-64 | ARM |
|---|---|---|---|
| Predictors | All in one loop, each a frame behind the one before ([wave.rs](src/wavpack/wave.rs)) | Assembly main loop, AVX2; on Intel's processors with `vpmaddwd` | NEON with `rdm`, or assembly, one predictor after the other ([small.rs](src/wavpack/arm/small.rs), encoding [ahead.rs](src/wavpack/arm/ahead.rs)): `all_in_one` chooses by core and mode |
| Entropy reader | Table of codes | Assembly, another for Intel's processors (`lean_word`) | Assembly |
| Entropy writer, stereo | Table of codes | Assembly, AVX2 and AVX-512 | Assembly |
| MD5 | FLAC's | Woven into the encoder's prediction loop | FLAC's assembly |
| Checksums and memory | Eight values at a time; blocks' memory kept | Same | Same |
| Extra mode | Likeliest presets trained eight at once | AVX2 | NEON on large cores |
| Hybrid, reading words | State in registers, code for each channel, no branch on a bit | Assembly: one refill a frame, classes from vectors | Assembly, the vectors' work spread over the next sample |
| Hybrid, encoding | All predictors' work for a frame at once (`Bank` in [hybrid.rs](src/wavpack/hybrid.rs)) | Whole frames in assembly, AVX2 (`frames_with`); mono in intrinsics | The same, NEON |
| Hybrid, noise shaping | One division a frame, exact only near a rounding edge ([shaping.rs](src/wavpack/shaping.rs)) | Compiled for AVX2; taken off in vectors | Portable |
| DSD fast, decoding | Pooled memory | Eight blocks, a lane each | Two blocks by turns, assembly |
| DSD fast, encoding | One multiplication for a table's start and share | Two blocks by turns, assembly | The same, but not on the A76 |
| DSD high, decoding | Portable vector loop | Eight blocks, assembly, AVX2 or AVX-512 | Eight blocks, assembly |
| DSD high, encoding | Fast form only made when it could win | Both channels' filters beside the coder, assembly | The same |

- A port of WavPack 5.9.0. Files are those of `wavpack --no-threads` byte for byte; DSD's are those of `-m` for a DFF, but for the total
  length, which only the first block has. Floating point goes to FFmpeg, hybrid or not.
- Hybrid ([hybrid.rs](src/wavpack/hybrid.rs), [shaping.rs](src/wavpack/shaping.rs)): a lossy .wv, and a .wvc beside it that makes it lossless. Files are those of
  `-b<kbps>`, with or without `-c`, again but for the total length. Each word waits for the one before, as its limit follows the level; decoding uses the lossless predictors.
- Two values stored one by one and then loaded as a pair cost the hybrid loops up to half their time, and the compiler makes such loads by itself:
  hence `Level`, results passed by value, and `Lanes::pairs`. Look for it first when a change there makes them slow.
- The hybrid assembly does whole frames: with only parts of one in it the compiler moves all vectors through memory around them. It leaves silence, very long
  codes and the last bytes to the Rust loops; words of classes above 3 go to `Put` one frame at a time.
- Rare paths of the hybrid assembly (exact samples, classes above 3, many steps) hardly come up in music at usual bitrates: test with 1024 kbps and more, too.
- Where the .wvc is damaged or lacks a block, that block is lossy and noted as damage. A .wvc of another file is ignored.
- The official decoder silences lossy blocks that are louder than their header says, which happens where music stops; barfoo plays them.
- A .wv and its .wvc move, copy and are deleted together (`wavpack::existing_correction`). One with a .wvc never goes to a renderer as it is.
- The converter's `Settings::hybrid`; `BARFOO_HYBRID=320c` for `barfoo convert` (without the c: no .wvc). DSD becomes PCM then.
- Damaged blocks play as silence, so what follows keeps its time.
- A DSD track is listed as 8-bit at 352,800 Hz or more (`Track::is_dsd_wavpack`). The converter keeps DSD as DSD when the target is
  WavPack and bits, rate, channels and gain are left as they are ([src/dsdsrc.rs](src/dsdsrc.rs)); qualities above Normal take the high mode.
- Tests: `vectors_do_as_the_loops_do`, `same_words`, `reference_presets`, `reference_hybrid`, `damaged_corrections`, `hybrid_files_with_exact_samples_come_back`, `vectors_encode_as_pairs_do`, `nothing_lost_is_as_lossless`,
  `usual_files_as_all_others`, `weights_as_the_exact_ones`, `reference_dsd`, `dsd_together_as_one_by_one`,
  `dsd_encoders_agree`. Run ARM's on a large and a small core.
- 32-bit ARM decodes eight blocks of the high mode at once, in assembly. Its filters stay in memory and shifting bytes out is a function of its own, as
  there are only sixteen vector registers.
- The order of ARM's DSD instructions comes from a search by a program: changing a line by hand easily costs 10%.
- No gain, don't add: AVX-512 for `wave::fan` or the PCM decoder, MD5 woven in on ARM; for hybrid files a fixed number of halvings, vectors for noise moved
  up when decoding (it is nearly always moved down); for DSD gathers, sixteen lanes, eight lanes
  for ARM's fast mode, vectors for one channel.
- No gain on Intel's processors, don't add: in the AVX2 loop of DSD's high mode gathers by broadcasts, shifts by shuffles or the other channel's filter woven
  in (2% at most, as two chains of about 30 cycles bound it); in the entropy writer one shift instead of two or masks for its blends; `vpmaddwd` for
  the hybrid encoder's predictors (1 to 3%).
- Not tried on a real SACD or renderer.

## DST ([src/dst.rs](src/dst.rs))

| Part | Rust, all processors | x86-64 | ARM |
|---|---|---|---|
| Bit loop | Newest 16 bits from tables, the rest summed ahead from `Rows` | Assembly, AVX2: adds a row every fourth bit | Assembly, 32-bit multiplications; orders of their own from 3 channels on for the A55 ([small.rs](src/dst/arm/small.rs)) and the A510, A715 and X3 ([a510.rs](src/dst/arm/small/a510.rs)) |
| Several frames | One by one | Four in one AVX2 vector, eight in two or one AVX-512 vector (two halves for mono) ([many.rs](src/dst/many.rs)) | Single frames by default, four with `BARFOO_DST=neon4` ([neon.rs](src/dst/neon.rs)) |

- A change of filter replays the last 128 bits from the output, leaving the newest four for the bit loop. No separate sample history.
- Portable Rust expands the probability tables for mono and stereo. From three channels up it uses a shorter loop
  when every filter in the frame has at most 32 taps.
- Both ARM assembly loops skip the unused sums for frames with at most 32 taps throughout. They use fixed probabilities
  when each channel has a constant table for the current stretch, except on 64-bit cores with orders of their own (not the A76) with longer
  filters from three channels up, where those are faster. ARM64 also expands varying stereo probabilities.
- Four-frame NEON is experimental. It needs four coded frames with valid headers per batch. With fewer it reuses the
  parsed headers for single-frame decoding. Enabling it replaces the usual ARM playback thread splitting.
- On x86-64 the bit loop rounds filter lengths up to 16, 64 or 128 taps and skips the rest. Batches also have 32- and 96-tap paths.
  Mono batches update all 128 taps and keep that length across probability changes.
- On x86-64, three or four coded frames use four lanes. With three frames and more than two channels, use them only for filters up to 32 taps
  throughout. Five through eight frames use eight lanes, with the same short-filter restriction for five on AVX2 with four or more channels.
- In x86-64 batches, `add_rows` advances the predictions in place. Each vector reads eight sums ahead of where it writes.
- For one frame of mono or stereo, x86-64 assembly keeps constant probabilities in registers and indexes varying ones directly by
  prediction magnitude. The sum of absolute filter coefficients bounds how far to repeat the last probability.
- In x86-64 batches, each channel skips lookups when all its lanes have constant tables. The other lookups read two 32-bit entries
  at once and the multiplication uses only the first.
- Ported from libdstdec. `DstFrames` is what playback, the converter and the DSF stream use.
- `cargo test dst::` compares all versions with fixed checksums. `barfoo dstbench <sacd.iso> [frames] [stereo|multi]` times real frames;
  its MD5 must not change.
- No gain, don't add: AVX-512 VNNI for one frame, two frames interleaved in scalar assembly, prefetching `Rows`.

## MLP and TrueHD ([src/mlp](src/mlp/mod.rs))

| Part | Rust, all processors | x86-64 (AVX2) | ARM |
|---|---|---|---|
| Residuals | From a register, refilled rarely | Assembly, a row read while an earlier one is predicted; AVX-512's registers | Assembly: the same on large cores; small ones read a block first |
| Predictors | Two channels in one loop, a version for each pair of orders | All channels in a vector, in that loop | Large cores in that loop, small ones two channels at a time |
| Matrices | Zeros skipped | Assembly up to 9 terms, intrinsics for 10 | Assembly |
| Noise | 64 bits at a time, only when used | Rust | Second kind in assembly |
| Checksum and output | Sixteen bytes a step | One pass with shift and range check | One pass |

- A port of the crate `truehd` 0.9.0 (Apache 2.0). FFmpeg's decoder is LGPL: run it as a check, never copy it.
- The largest set of up to 7.1 is decoded. The fourth substream is Atmos's (below). Passthrough stays FFmpeg's.
- A unit that can't be decoded is silence for its length, up to the next restart point, and is logged.
- A stream that changes its channels in the middle, as on discs with stereo tracks after those in 5.1, goes on in the first ones: channels go
  where they belong, unchanged, and the others are silent (`remix` in mlpsrc.rs). A change of its rate is an error.
- A unit that comes again where streams were joined isn't heard twice (`End::again`). After a seek `Mlp::look_ahead` takes the time from
  later units, as FFmpeg's first may be 11 ms off.
- `Fast::columns` must begin at a whole cache line. Constants for the checksum must be `const`.
- On the A55 changing a line of assembly easily costs a lot: count cycles again.
- Tests: `random_streams_as_ffmpeg`, `random_truehd_as_ffmpeg`, `assembly_as_the_plain_loops`, `ffmpegs_files_come_back`.
- No gain, don't add: two substreams read in one loop, matrices over whole rows on ARM, larger tables on x86-64.
- Not tried on a real disc or the phone.

## Dolby Atmos ([src/atmos](src/atmos/mod.rs))

| Part | Rust, all processors | x86-64 | ARM |
|---|---|---|---|
| Fourth substream | Residuals from a register, channels in pairs | MLP's assembly (`fast::read_wide`) | MLP's assembly, two fours on large cores |
| Its matrices | A loop for each number of terms | AVX2 | NEON |
| Panner | Only the grid points an object reaches, no libm | AVX2 and FMA | NEON |
| Mixing and limiter | Samples converted once; limiter only shifts when nothing is loud | AVX2 | NEON |
| Headphone filters | Sum and difference: two filters instead of four | AVX2 and FMA | Assembly |

- Only rendered when the setting `atmos` (Settings > Outputs, the app's Player settings, `BARFOO_ATMOS`) names a layout of
  `atmos::LAYOUTS`. Off is the default, and stays bit for bit the ordinary channels. It counts for every output and the converter.
- Metadata is read by [src/mlp/oamd.rs](src/mlp/oamd.rs) (from the crate `oamd`). The renderer is barfoo's own, after ETSI TS 103 420 and
  ITU-R BS.2127-1; Dolby's isn't published. What no source tells is barfoo's choice: levels of surrounds and heights where
  they are folded down, divergence, a shortest fade of 32 samples.
- `Limiter` holds 4 ms back, so a read must give more than that. Seeks begin 0.25 s earlier, for the metadata.
- `config::with_atmos` turns it off for the disc probe, which must see the disc's channels.
- FLAC and AAC hold 8 channels: more are mixed to 7.1. ALSA refuses a layout with heights if the device's map has none.
- Vectors and plain code may differ by rounding here. Tests: `objects_by_all_ways`, `sums_as_the_plain_ones`, `filters_as_one_by_one`.
- Not tried: a real Atmos stream, speakers with heights, listening.

## DTS-HD Master Audio ([src/dts](src/dts/mod.rs))

| Part | Rust, all processors | x86-64 | ARM |
|---|---|---|---|
| Core's synthesis and LFE | Eight samples of a band at once, products in `f64`, which are exact (`Eight` in [fast.rs](src/dts/fast.rs)) | Intrinsics, AVX2 and AVX-512; the window makes two outputs from each load | The same in NEON, in whole numbers |
| Core's samples | Codes read several at a time, digits from tables, whole rows scaled at once, two bands predicted together | Compiled for AVX2, scaled by intrinsics | Scaled in NEON |
| Rice codes | Two to eight at a time, their length checked once a group | Assembly, two segments by turns when they have 128 samples or more ([x86.rs](src/dts/x86.rs)) | Portable |
| Predictors | A loop for each order | Intrinsics, up to eight channels of all sets at once: sums that move on, a loop for each two orders, AVX-512's registers | NEON, unrolled for each two orders with 7 or 8 channels |
| Joining two bands | One step after another | Intrinsics, AVX2: all steps at once for eight samples | The same in NEON |
| Output | Eight by eight, turned round | SSE2 | NEON |

- A port of the crates `karbon-audio` and `karbon-audio-lgpl` 0.3.6, after FFmpeg's decoder; FFmpeg's source may be followed here.
- Only for streams with a lossless part (`dtssrc::is_lossless`); any other kind goes back to FFmpeg. DTS:X objects aren't decoded.
- The core is decoded in fixed point, as the lossless part is the difference to it. Seeks begin `PREROLL` earlier,
  but not in a Blu-ray clip before with times of its own (`Title::encoded_from`).
- Where a clip of a Blu-ray ends its last packet reaches past the junction, also when the next one's times go on from it. `join` in dtssrc.rs
  finds the next clip's first packet by its time, cuts what is over and starts the decoder afresh.
- A playlist's clips may differ in rate and channels. A track has the format of the clip it begins in; others are converted to it (`Converter`).
- Some discs have PCM in clips that their playlist lists as DTS. Such packets are told by their header (`lpcm`), only on Blu-rays.
- Packets that can't be decoded for a second are silence of their length.
- The last entries of `MOD64_A` and `MOD64_C` in tables.rs follow FFmpeg, not the crate.
- What can't be decoded right after a seek isn't heard, but its length counts: else a chapter begins a packet late.
- Tests: `two_rows_as_one_by_one`, `predictors_as_the_plain_ones`, `all_versions_agree`, `random_cores_as_ffmpeg`,
  `random_lossless_as_ffmpeg` (`BARFOO_DTS_ROUND` runs one round), `files_as_ffmpeg` (ignored; `BARFOO_DTS_FILES`). FFmpeg can't check more than two XXCH channels, or an LFE in core frames of 256 samples.
- Speed is measured on the decoder alone, on packets in memory.
- Predictors in vectors only look for clipping, and make a block again where there was some.
- Vectors must not be made in closures or `array::from_fn`: AVX2 was less than half as fast with them. Rice codes neither:
  a closure isn't compiled for BMI2.
- No gain, don't add: the synthesis' history in 32 bits; on 64-bit ARM FLAC's assembly for Rice codes; on ARM two segments' Rice codes by turns (assembly, three ways), a Rice loop for
  each parameter, `f64` for the synthesis. The window's loop there already keeps the multiplier busy.
- Not tried on a real disc or the phone.

## Tags ([src/tags.rs](src/tags.rs))

- Only the fields asked for change; what barfoo doesn't show stays, and so does the audio, byte for byte. FLAC is edited by
  `tags::edit_flac`; MP3, Ogg and MP4 with lofty ([src/tags/edit.rs](src/tags/edit.rs)); WavPack's APEv2 with lofty. [libavformat](src/tags/remux.rs) copies
  packets when the native MP4 editor cannot relocate the index or strip tags. Ogg FLAC uses the native FLAC metadata editor. MP3 stripping copies the audio region.
- Files are replaced by a finished copy (`tags::replace`), or FLAC changed in place when the padding allows. Links stay links.
- Discs and formats without tags of their own use an XML beside the file ([src/metabase.rs](src/metabase.rs)).

## MP3 and AAC encoding ([src/lossy.rs](src/lossy.rs))

- Through FFmpeg's libraries, in the process. Never run `lame` or `ffmpeg` to encode.
- Android and Windows have LAME 4.1 inside libavcodec. A new version: `LAME=` in `android/native/build-deps.sh`; `version` and `SHA512` in
  [windows/ports/mp3lame](windows/ports/mp3lame/portfile.cmake). Then run `windows\setup-deps.ps1` again before `windows\build.ps1`, which does not notice old libraries.

## Seeking on discs ([src/bluray.rs](src/bluray.rs), [src/dvda.rs](src/dvda.rs))

- FFmpeg's `correct_ts_overflow` is off for Blu-rays: it takes a clip whose times are lower than the first one's for a clock that has run over.
- libbluray seeks by the picture, and the sound there may begin later: `Decoder::seek` then goes back further and trims.
- Clips with a still for a picture may have one entry point, at their start, and libbluray goes nowhere else. `Playlist` then reads the clip's file itself,
  and `Seeker` finds the place by the stream's clock. Hence FFmpeg gets the stream from barfoo, not from its `bluray:` protocol.
- Some home-made DVD-Audio discs have times at half the speed, or none that move: `clock_of` finds out at the first seek.

## DLNA ([src/httpd.rs](src/httpd.rs), [src/profile.rs](src/profile.rs))

- `Server::choose` sends what the renderer's profile says it plays: the original file, else DSF, else WAV (`Profile::wav`). Without a
  profile, `untested_mime` and `UNTESTED_WAV` apply. Device quirks belong in a profile, not there.
- Profiles are JSON in `dlna-profiles/` beside `barfoo.db`, named by the device's UDN.
- A renderer reports PLAYING even when silent: only a listener's answer is certain (`heard`). Lost contact or a blocked port must never
  be recorded as an unsupported format.
- The window and the app share one format test ([src/formattest.rs](src/formattest.rs), `/api/test`). No track starts on the renderer meanwhile.

## Windows

- [src/output_windows.rs](src/output_windows.rs) stands in for [src/output.rs](src/output.rs): change their interface together. `Out::Hdmi` is WASAPI
  exclusive mode, `Out::PipeWire` shared mode.
- `windows\setup-deps.ps1` once, then `windows\build.ps1` (`test` runs the tests, `-DaemonOnly` leaves GTK out), `windows\package.ps1`.
  `windows\build-native.ps1` takes the same arguments and builds for this processor alone, into `target\native`.
- A symbolic icon GTK doesn't bundle needs an SVG in `windows/icons`.

## Android app ([android](android))

**Phone output** (`Out::Phone`): the engine publishes each track (`Server::publish_phone`) and names it in `/api/state`; the app's
`PhonePlayback` service plays it and posts `/api/phone/report`. High quality is the original file when Android plays it and it is at most
16-bit stereo, else FLAC; Low is LAME V4. A seek in an encoded stream is a new one with `?start=`.

**Player mode**: `EngineService` runs `barfoo daemon` on the device, shipped as `libbarfoo.so`, with the API on 127.0.0.1 only.

- Build: `android/native/build-deps.sh <abi>` once, `android/native/build-engine.sh <abi> [debug]`, then Gradle. ABIs: `arm64-v8a`, `armeabi-v7a`
  (32-bit devices; needs `rustup target add thumbv7neon-linux-androideabi`), `x86_64` (emulator). Needs rustup's toolchain in `~/.cargo/bin`.
- Release: `gradle assembleRelease`, then `android/native/sign-release.sh`. The user types the key's password; never ask for it. A debug
  build won't install over a release build.
- Output ([src/output_android.rs](src/output_android.rs)): System in stereo is AAudio. HDMI, and System with more channels, are played by the app's `AudioSink`
  through an `AudioTrack`, as a program without Java can't have several channels past the mixer, or IEC 61937. No USB bit-perfect mode.
  - [src/applink.rs](src/applink.rs) speaks with it over a local socket (`BARFOO_SINK`), each message answered, and names the ways to lay out the channels,
    best first; the app takes the first that Android plays. With too few speakers `convert::matrix` folds them.
  - Android says that it has a way past its mixer, not that it used it: a driver that refuses PCM isn't noticed. Never call PCM direct for sure.
  - Bitstreams are tried when the device lists the codec, and decoded when Android refuses (`Hdmi.refused`).
  - Before Android 12 more than 16 bits go out as float, which holds 24.
  - To test without an amp: on the rooted emulator bind-mount a `primary_audio_policy_configuration.xml` with an HDMI device over the vendor's and restart
    `audioserver`. Its driver refuses HDMI, so nothing really plays there past the mixer.
  - Not tried: a real HDMI device.
- Covers: `GET /api/art/<track id>`, the file as it is ([src/art.rs](src/art.rs), `of_track`): the folder's picture, on shares too, else the one in the track.
- Shares: [src/smb.rs](src/smb.rs) (libsmb2) and [src/nfs.rs](src/nfs.rs) (libnfs), pooled in [src/vfs.rs](src/vfs.rs). After a failed call never
  `smb2_disconnect_share`: destroy the context. NFS servers must accept ports above 1023 (`insecure`). Not on shares: Blu-ray folders,
  writing tags.
- The engine prints `barfoo: busy` and `barfoo: idle`; the service holds its locks only while busy. What the engine must react to goes
  through `remote::Wake`. Settings are changed in its file, then `POST /api/reload`.
- The app uses its own colours (Ui.kt): white text on the primary blue at 4.5:1 or better.
- The app has no screens for converting or tagging.
- **TV interface** ([Tv.kt](android/app/src/main/java/org/barfoo/remote/Tv.kt)): the main screen for a remote, in both modes, on devices that `television` takes
  for one or when chosen in the menu. Search, adding music and the folder picker have their own there ([TvScreens.kt](android/app/src/main/java/org/barfoo/remote/TvScreens.kt));
  the others are the phone's, made usable by [Controls.kt](android/app/src/main/java/org/barfoo/remote/Controls.kt).
  - `TvList` has the focus as a whole and moves its own mark, from where that is at each press: presses come faster than the screen is drawn.
  - In shared screens use `MainButton`, `LineButton` and `PlainButton`, not Material's, `Modifier.begin()` where the remote is to start, and
    `Modifier.remoteField()` on text fields, which otherwise keep the arrows.
  - Everything must be reachable from the menu (OK held, or the menu button). A button still held when a menu opens isn't for the menu.
- Media buttons: `Buttons` has Player mode's media session, told by the engine's `barfoo: now` lines (only what is new: `Session` in remote.rs).
  With the TV screen up it takes them itself.
- Try it on the emulator with `wm size 1920x1080`, `wm density 320` and `input keyevent DPAD_DOWN` and so on.
- Android and Windows use FFmpeg with libopus and without libswresample. Only Linux reference tests call libswresample directly.
- The Android engine links libsoxr.a and libbluray.a directly. Build FFmpeg without duplicate copies of either library.
- Emulator: the host is `10.0.2.2`. Running the arm64 engine there by hand needs `-C link-arg=-Wl,-rpath,<folder>`, and `barfoo convert` may
  crash in `libndk_translation.so` as it exits, after its files are finished.
- The 32-bit engine hasn't been run on a 32-bit Android: only its code, statically linked, on an A55 under Linux and in `qemu-arm-static`.
