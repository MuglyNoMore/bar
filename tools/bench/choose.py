#!/usr/bin/env python3
"""Chooses music for suite.py from the tracks in barfoo's playlists, and cuts the clips. See README.md.

Writes ~/.config/barfoo/suite.tsv (clip, subtrack, start, seconds, file) and the clips into ~/.local/share/barfoo-suite.
Clips that are listed are only cut again, so the list stays as it is until it is deleted.
"""
import collections, concurrent.futures, hashlib, os, sqlite3, struct, subprocess, sys
import suite

LIST, CLIPS = suite.LIST, suite.CLIPS
DB = os.path.join(suite.HOME, ".local/share/barfoo/barfoo.db")
WANTED, SECONDS = 5, 5
RAW = os.path.join(suite.WORK, "bin", "now-x86_64-cut")
OWN = {"mlp": "mlp", "truehd": "thd", "dts-hd ma": "dts", "dst": "dst"}


def candidates():
    """Clip's name without its number -> tracks of different albums, in an order that is always the same"""
    db = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    found = collections.defaultdict(dict)
    q = "select path,subtrack,duration,start_s,codec,rate,bits,channels,album from tracks where duration>60"
    for path, sub, length, start, codec, rate, bits, ch, album in db.execute(q):
        khz = f"{rate / 1000:g}"
        if codec == "flac" and path.lower().endswith(".flac"):
            name, secs, at = f"flac-{bits}.{khz}.{ch}ch|flac", SECONDS, start + length / 2
        elif codec == "wavpack" and path.lower().endswith(".wv") and bits < 32:
            what = "dsd" if bits == 8 else bits
            khz = f"{rate // 44100 * 8}" if bits == 8 else khz
            name, secs, at = f"wvreal-{what}.{khz}.{ch}ch|wv", 3 if bits == 8 else SECONDS, start + length / 2
        elif codec in OWN and (codec != "dst" or path.lower().endswith(".iso")):
            if codec == "dst":
                name = f"dst-{rate // 44100}.{ch}ch|dst"
            else:
                name = f"{OWN[codec]}-{bits}.{khz}.{ch}ch|{OWN[codec]}"
            secs, at = 3 if codec == "dst" else SECONDS, length / 2
        elif codec == "dsd_lsbf_planar" and path.lower().endswith(".dsf") and ch in (2, 6):
            name, secs, at = f"dsd-{rate // 44100 * 8}.{ch}ch|dff", 3, 30
        else:
            continue
        key = hashlib.sha256(f"{path}|{sub}".encode()).hexdigest()
        where = path if path.lower().endswith(".iso") else os.path.dirname(path)
        old = found[name].get(where)
        if not old or key < old[0]:
            found[name][where] = (key, sub, round(at, 2), secs, path, album)
    out = {}
    for name, d in found.items():
        seen, tracks = set(), []
        for t in sorted(d.values()):
            if t[5] and t[5].lower() in seen:
                continue
            seen.add((t[5] or "").lower())
            tracks.append(t)
        out[name] = tracks
    return out


def cut_wavpack(path, part, secs, rate, out):
    """Whole blocks from a part of the file on, as they are: a changed header would no longer fit its checksum."""
    def head(b):
        size, _, _, _, _, _, count, flags = struct.unpack("<IHBBIIII", b[4:28])
        return size + 8, count, flags

    with open(path, "rb") as f:
        f.seek(int(os.path.getsize(path) * part))
        b = f.read(1 << 22)
        at = -1
        while True:
            at = b.find(b"wvpk", at + 1)
            assert at >= 0, "no block"
            size, count, flags = head(b[at:at + 32])
            if size < 1 << 21 and count and flags & 0x800 and b[at + size:at + size + 4] == b"wvpk":
                break
        got, frames = [], 0
        while frames < secs * rate:
            while len(b) < at + 32 or len(b) < at + head(b[at:at + 32])[0]:
                more = f.read(1 << 22)
                assert more, "too short"
                b += more
            size, count, flags = head(b[at:at + 32])
            assert b[at:at + 4] == b"wvpk", "no block"
            got.append(b[at:at + size])
            at += size
            frames += count if flags & 0x1000 else 0
    open(out, "wb").write(b"".join(got))


def cut(name, track):
    """Why it can't be used, or None"""
    out = os.path.join(CLIPS, name)
    _, sub, at, secs, path, _ = track
    if "\t" in path or "\n" in path:
        return "name"
    try:
        if name.endswith(".wv"):
            rate = float(".".join(name.split(".")[1:-2])) * (1000 if "dsd" not in name else 44100 / 8)
            cut_wavpack(path, 0.5, secs, rate, out)
        elif name.endswith(".flac"):
            r = subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", str(at), "-i", path, "-t", str(secs), "-map", "0:a:0", "-map_metadata", "-1",
                                "-c", "copy", out], capture_output=True, text=True, timeout=60)
            if r.returncode:
                return r.stderr.strip()[:100]
        else:
            jobs = out + ".job"
            open(jobs, "w").write("\t".join([name, str(sub), str(at), str(secs), path]) + "\n")
            r = subprocess.run([RAW, "suite", "cut", jobs, CLIPS], capture_output=True, text=True, timeout=90, env=dict(os.environ, BARFOO_ATMOS=""))
            os.remove(jobs)
            if not r.stdout.strip().endswith("\tok"):
                return (r.stdout.strip().split("\t")[-1] or r.stderr)[:100]
        kind = name.split("-")[0].replace("wvreal", "wv")
        if kind == "dsd":
            return None
        jobs = out + ".job"
        open(jobs, "w").write(f"{kind}\t{name}\n")
        r = subprocess.run([RAW, "suite", "run", jobs, CLIPS, "0"], capture_output=True, text=True, timeout=120)
        os.remove(jobs)
        f = r.stdout.strip().split("\t")
        if f[-1] != "same":
            return f"{f[-2]} {f[-1]}"[:120]
        if not secs * 0.8 < float(f[2]) < 10:
            return f"{f[2]} s long"
        # Silence, or nearly
        if os.path.getsize(out) / float(f[2]) < 15000:
            return "almost silent"
    except (AssertionError, struct.error) as e:
        return str(e)
    except subprocess.TimeoutExpired:
        return "too slow"


def group(name, tracks):
    base, ext = name.split("|")
    got, bad = [], []
    for t in tracks[:WANTED * 3]:
        clip = f"{base}-{len(got) + 1}.{ext}"
        why = cut(clip, t)
        if why:
            bad.append(f"{why}: {os.path.basename(t[4])[:50]}#{t[1]}")
            continue
        got.append("\t".join([clip, *map(str, t[1:5])]))
        if len(got) == WANTED:
            break
    else:
        # What the last one that failed left there
        last = os.path.join(CLIPS, f"{base}-{len(got) + 1}.{ext}")
        if os.path.exists(last):
            os.remove(last)
    return base, got, bad


if __name__ == "__main__":
    os.makedirs(CLIPS, exist_ok=True)
    if os.path.exists(LIST) and not sys.argv[1:]:
        work = [l.rstrip("\n").split("\t") for l in open(LIST) if not l.startswith("#")]
        with concurrent.futures.ThreadPoolExecutor(6) as pool:
            for f, why in zip(work, pool.map(lambda f: cut(f[0], (0, f[1], float(f[2]), float(f[3]), f[4], "")), work)):
                if why:
                    print(f"{f[0]}: {why}")
        sys.exit()
    only = sys.argv[1:]
    todo = {n: t for n, t in candidates().items() if (len(t) >= 2 if not only else n.startswith(tuple(only)))}
    lines = []
    with concurrent.futures.ThreadPoolExecutor(6) as pool:
        for base, got, bad in pool.map(lambda x: group(*x), sorted(todo.items())):
            print(f"{base:24} {len(todo[next(n for n in todo if n.split('|')[0] == base)]):6} albums, {len(got)} clips", "; ".join(bad[:4]), flush=True)
            lines += got
    if only:
        print("\n".join(lines))
        sys.exit()
    with open(LIST, "w") as f:
        f.write("# clip\tsubtrack\tstart\tseconds\tfile\n" + "\n".join(lines) + "\n")
