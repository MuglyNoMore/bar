---
name: benchmark
description: Time barfoo's decoders against FFmpeg's and its encoders against their first versions, on the fixed suite of real music, on every CPU barfoo is made for, and update the speed tables in CLAUDE.md. Use when asked to benchmark barfoo, to compare its speed with FFmpeg, or to refresh the figures after a codec has changed.
---

# Benchmark suite

`tools/bench/suite.py` times, `tools/bench/report.py` makes the tables, `tools/bench/choose.py` made the list of music.
[tools/bench/README.md](../../../tools/bench/README.md) says how they work. For the speed of two commits on another x86-64
machine use `tools/bench/bench.py`.

## Rules

- Real music only, at most 10 seconds of a track. Never made-up streams: `barfoo bench` is for quick checks, not for these tables.
- The list `~/.config/barfoo/suite.tsv` stays as it is, so that figures can be compared. Don't choose again unless asked.
  It and the clips (`~/.local/share/barfoo-suite`) are the user's music: never commit them or put them anywhere public.
- The same FFmpeg version on every device, built from the same source with assembly on.
- One core at a time on each device: several at once make small cores' ratios about 3% worse. Different devices may run together.
- Nothing else may run on a device while it is timed, builds included. Ask before using this PC if it is busy, and stop only what you started.
- A phone is somebody's: ask first, do it before the others, remove `/data/local/tmp/barfoo-suite` afterwards and say when it is free.
- Every decoder line must end in `same`: barfoo's output is then FFmpeg's, bit for bit. Look into any `DIFFERS` or `error` before using a figure.

## Steps

1. `git status`; note the commit. The working tree is what gets timed.
2. If `target/bench/ffmpeg` is missing: `tools/bench/ffmpeg.sh x86_64-linux`, `arm64-v8a`, `armeabi-v7a`.
   If clips are missing: `suite.py build x86_64 . --cut`, then `choose.py`, which cuts the clips on the list again.
3. `suite.py build <x86_64|arm64|arm32>` for each kind of device. Only the working tree is built each time; first versions are kept.
   ARM programs must be `statically linked` (`file target/bench/bin/now-arm64`), else they crash at once.
4. Pilot: `suite.py time <target> <here|adb|ssh:user@host> <core>=<name> --only 'thd$' --tag pilot`.
5. In the background: the same without `--only`, with a tag for the device. How to reach the devices, and which core is
   which, is in the memory `target-machines`. A Windows PC has a Claude session of its own: send it the files and the steps in the README.
6. `report.py <results...> --spread`: how many times as fast, the range over the clips, and the multiple of real time.
7. Compare with the tables in CLAUDE.md. More than 3% slower is worth repeating, then telling the user, with the codec and the device.
8. Update the tables in CLAUDE.md (`report.py <title>=<result>+<result>... --markdown`) and `tools/bench/speeds.tsv` (`--spread`), without dates or history, and run `./check-personal.sh` on the files that changed. Commit only when asked.
