#!/usr/bin/env python3
"""Makes tables of suite.py's results: how many times as fast barfoo is as FFmpeg, or as its first version. See README.md."""
import collections, glob, math, os, re, statistics, sys
from suite import RESULTS


def fields(text):
    secs, cycles = text.split("=")[1].split("/")
    return float(secs), int(cycles)


def ratio(a, b):
    """In cycles where both were counted, as clocks change; else in time."""
    return a[1] / b[1] if a[1] and b[1] else a[0] / b[0]


def read(path):
    """(kind, format and mode) -> [(times as fast, multiple of real time)] for each clip"""
    out, runs, bad, version = collections.defaultdict(list), collections.defaultdict(lambda: collections.defaultdict(list)), [], ""
    for line in open(path):
        f = line.rstrip("\n").split("\t")
        if line.startswith("= "):
            version = line.split()[1]
        elif len(f) < 5 or f[2] == "error" or f[-1] == "DIFFERS":
            bad.append(line.strip())
        elif f[3].startswith("ffmpeg"):
            ff, own = fields(f[3]), fields(f[4])
            out[f[0], group(f[1])].append((ratio(ff, own), float(f[2]) / own[0]))
        else:
            runs[f[0], f[1]]["now" if version == "now" else "first"].append((fields(f[3]), float(f[2])))
    for (kind, clip), r in runs.items():
        if len(r) < 2:
            bad.append(f"{kind} {clip}: only {', '.join(r)}")
            continue
        best = {v: (min(t[0][0] for t in l), min(t[0][1] for t in l)) for v, l in r.items()}
        out[kind, group(clip)].append((ratio(best["first"], best["now"]), r["now"][0][1] / best["now"][0]))
    return out, bad


def group(clip):
    """A clip's name without its number and ending"""
    return re.sub(r"-\d+$", "", clip.rsplit(".", 1)[0])


def mean(values):
    return math.exp(statistics.fmean(map(math.log, values)))


CHANNELS = {"1": "1.0", "2": "2.0", "4": "4.0", "5": "5.0", "6": "5.1", "8": "7.1"}
MODE = {"fast": "fast", "normal": "normal", "high": "high", "veryhigh": "very high"}
TITLES = {
    "flac": "FLAC decoding", "wv": "WavPack decoding", "dst": "DST decoding", "mlp": "MLP decoding", "thd": "TrueHD decoding", "dts": "DTS-HD Master Audio decoding",
    "encflac": "FLAC encoding", "encwv": "WavPack encoding", "enc-hybrid": "Hybrid WavPack encoding", "encdsd": "DSD in WavPack, encoding",
    "wvc": "Hybrid WavPack with its .wvc, decoding", "atmos": "Dolby Atmos, decoding and rendering",
}


def label(kind, fmt):
    """(table, row, what to sort the rows by)"""
    what, rest, *mode = fmt.split("-")
    bits, khz, ch = re.fullmatch(r"(?:(dsd\.?|\d+)\.?)??(\d+(?:\.\d)?)\.(\d)ch", rest).groups()
    dsd = kind == "dst" or what == "dsd" or (bits or "").startswith("dsd")
    row = (f"DSD{khz}" if dsd else f"{bits}/{khz}") + " " + CHANNELS[ch]
    order = [dsd, 0 if dsd else int(bits), float(khz), int(ch)]
    extra = ""
    if kind.startswith("encflac"):
        table, extra = "encflac", "level " + kind[-1]
    elif kind.startswith("encwv"):
        table, extra = "encwv", [*MODE.values(), "extra"][int(kind[-1])]
    elif kind.startswith("enchyb"):
        table, extra = "enc-hybrid", (".wv and .wvc, " if kind[6] == "c" else "") + list(MODE.values())[int(kind[-1])]
    elif kind.startswith("encdsd"):
        table, extra = "encdsd", kind[6:]
    elif kind.startswith("atmos"):
        table, row = "atmos", kind[6:]
    else:
        table = kind
        if mode:
            extra = ("hybrid " if what == "hyb" else "") + MODE[mode[0]]
        elif what == "wvreal":
            extra = "as found"
    return table, row + (", " + extra if extra else ""), (what == "hyb", kind.startswith("enchybc"), *order, kind[-1] if kind.startswith("enc") else list(MODE).index(mode[0]) if mode else 9)


def markdown(names, columns):
    tables = collections.defaultdict(list)
    for key in {k for c in columns for k in c}:
        table, row, order = label(*key)
        n = max(len(c.get(key, [])) for c in columns)
        tables[table].append((order, row, n, [f"{mean([r for r, _ in c[key]]):.1f}" if key in c else "" for c in columns]))
    for t, title in TITLES.items():
        print(f"**{title}**\n\n| | Clips | {' | '.join(names)} |\n|---|---|{'---|' * len(names)}")
        for _, row, n, cells in sorted(tables[t]):
            print(f"| {row} | {n} | {' | '.join(cells)} |")
        print()


def main():
    """report.py <names...>: a column for each result file, by its name without .tsv; with --spread, how far the clips differ;
    with --markdown, the tables of CLAUDE.md, where <title>=<file>+<file> names a column"""
    names = [a for a in sys.argv[1:] if not a.startswith("--")]
    columns = []
    for n in names:
        merged = {}
        for path in sorted(sum((glob.glob(f"{RESULTS}/{x}.tsv") for x in n.split("=")[-1].split("+")), [])):
            data, bad = read(path)
            merged |= data
            for b in bad:
                print(f"# {n}: {b}", file=sys.stderr)
        columns.append(merged)
    if "--markdown" in sys.argv:
        return markdown([n.split("=")[0] for n in names], columns)
    print("\t".join(["what", "format", "clips", *names]))
    for key in sorted({k for c in columns for k in c}):
        cells = []
        for c in columns:
            v = [r for r, _ in c.get(key, [])]
            speed = mean([s for _, s in c[key]]) if v else 0
            cells.append("-" if not v else f"{mean(v):.2f} ({min(v):.2f}-{max(v):.2f}) {speed:.4g}x" if "--spread" in sys.argv else f"{mean(v):.2f}")
        print("\t".join([*key, str(max(len(c.get(key, [])) for c in columns)), *cells]))


if __name__ == "__main__":
    main()
