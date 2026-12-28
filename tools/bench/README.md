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
