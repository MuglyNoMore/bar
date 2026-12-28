# Tests and timings on another machine

`bench.py` builds barfoo here and runs it on another x86-64 Linux machine over ssh, for example one without AVX-512.
That machine needs the same FFmpeg, libbluray and glibc versions or newer ones, `taskset`, and a login by key, but no Rust.
What is sent goes into a new folder in `/tmp` there, which is removed afterwards.

    export BENCH_HOST=user@machine
    tools/bench/bench.py test                    # the test suite (without the window's tests)
    tools/bench/bench.py compare <old> [<new>]   # speed of two commits; the working tree if <new> is left out

`compare` runs the two versions by turns on one core and compares cycles outside the kernel, which other work on the
machine disturbs less than times; where cycles can't be counted, processor time. It says where the new version is slower by
more than `--noise` per cent, and where what comes out differs between the versions or from what this machine makes.
It ends with 1 if there is anything to look at. `--only flac,wv` does only some kinds.

The music is listed in `~/.config/barfoo/bench-jobs.tsv` (`--jobs`): files that both machines have at the same path.
A line has five fields with tabs between: a name, the subtrack, where to start, how many seconds, and the file. The name's
first part says what is done:

- `enc-`: FLAC and WavPack encoding, hybrid too. `encdsd-`: DSD in WavPack.
- `dst-`: the DST decoder alone, on an SACD image; `2ch` in the name takes the stereo tracks.
- `atmos-`: decoding with Atmos rendered for 7.1.4.
- Any other: decoding. A file that begins with `@` is one that an `enc` job wrote, as `@enc-cd-wv1.wv`.

`bench.rs` goes into the program of each version for this; its parts are left out where a version lacks what they time.

# Against FFmpeg, on real music

`suite.py` times barfoo's decoders beside FFmpeg's, and what FFmpeg has no counterpart for (the encoders, WavPack with a
correction file, Dolby Atmos) beside the version of barfoo that first did it. The speed tables in CLAUDE.md come from it.

    tools/bench/ffmpeg.sh x86_64-linux          # once: the same FFmpeg for every device; arm64-v8a, armeabi-v7a too
    tools/bench/suite.py build x86_64           # or arm64, arm32: the working tree and the first versions
    tools/bench/suite.py time x86_64 here 2=zen4
    tools/bench/suite.py time arm64 adb 1=small,8=large --tag phone
    tools/bench/report.py phone.small phone.large --spread
    tools/bench/report.py X3=phone.large A510=phone.small --markdown    # the tables of CLAUDE.md

- The music is listed in `~/.config/barfoo/suite.tsv`: clip, subtrack, start, seconds, file. `choose.py` chose it from the
  tracks in barfoo's playlists, up to five albums for each codec, size of sample, rate and number of channels, and cuts the clips into
  `~/.local/share/barfoo-suite`. With a list there it only cuts those clips again. It needs `suite.py build x86_64 . --cut` first.
- A clip is some seconds from the middle of a track (DSD: from its beginning), its packets as they are. WavPack files are made
  from the clips with the official `wavpack`, but for a few real ones. All clips are real music.
- Both decoders get the packets from memory, in one process, on one thread and one core, by turns. The best of at least two turns
  counts, in cycles outside the kernel, or in time where those can't be counted. FFmpeg decodes DSD to DSD, not to PCM.
- `same` at the end of a line: both gave the same samples. FLAC's MD5 is checked by neither.
- Programs for ARM are static, so one runs on Android and on Linux. `suite.rs` goes into the program of each version, without the parts
  between `//? file: text` and `//? end` that a version has no code for.
- Windows: `ffmpeg.sh x86_64-windows` makes DLLs with import libraries. `FFMPEG_DIR` is that folder when barfoo is built there with
  `suite.rs` in it (`suite.py source <folder>` writes each version's sources); then
  `start /affinity <mask> /wait /b barfoo.exe suite run <jobs> <folder> 0.15`.
- `speeds.tsv` is what `--spread` gave for the tables in CLAUDE.md: the geometric mean over the clips, the range, and the multiple of real time.
