#!/usr/bin/env python3
"""Times barfoo's decoders against FFmpeg's, and its encoders against their first versions, on real music. See README.md."""
import argparse, concurrent.futures, glob, hashlib, os, re, shlex, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
WORK = os.path.join(REPO, "target", "bench")
HOME = os.path.expanduser("~")
CONFIG = os.path.join(HOME, ".config/barfoo")
LIST = os.path.join(CONFIG, "suite.tsv")
CLIPS = os.path.join(HOME, ".local/share/barfoo-suite")
MADE, RESULTS = CLIPS + "/made", CLIPS + "/results"
# What the official encoder makes of the clips, and what barfoo's encoders are timed with
MODES = {"fast": ["-f"], "normal": [], "high": ["-h"], "veryhigh": ["-hh"]}
PCM = ("16.44.1.2ch", "24.48.2ch", "24.96.2ch", "24.192.2ch", "24.48.6ch", "24.96.6ch")
HYBRID = {"16.44.1.2ch": 320, "24.96.2ch": 900}
ENCODE = ("16.44.1.2ch", "24.96.2ch", "24.192.2ch", "24.96.6ch")
# What FFmpeg has no counterpart for is compared with the version of barfoo that first did it.
FIRST = {"encflac": "16c51a6", "encwv": "dd2a39c", "encdsd": "851b32f", "enchyb": "48a4b44", "wvc": "48a4b44", "atmos": "d33b771"}
TARGETS = {
    "x86_64": ("x86_64-unknown-linux-gnu", "x86_64-linux", None),
    "arm64": ("aarch64-linux-android", "arm64-v8a", "aarch64-linux-android"),
    "arm32": ("thumbv7neon-linux-androideabi", "armeabi-v7a", "armv7a-linux-androideabi"),
}
# Android's sound library isn't there for a static program, which never plays anything.
AAUDIO = """#define F(n) int n(void) { return 0; }
F(AAudio_createStreamBuilder) const char *AAudio_convertResultToText(int r) { return "stub"; }
F(AAudioStreamBuilder_delete) F(AAudioStreamBuilder_openStream) F(AAudioStreamBuilder_setBufferCapacityInFrames) F(AAudioStreamBuilder_setChannelCount)
F(AAudioStreamBuilder_setFormat) F(AAudioStreamBuilder_setPerformanceMode) F(AAudioStreamBuilder_setSampleRate) F(AAudioStreamBuilder_setSharingMode)
F(AAudioStreamBuilder_setChannelMask) F(AAudioStream_close) F(AAudioStream_getBufferCapacityInFrames) F(AAudioStream_getChannelCount) F(AAudioStream_getFormat)
long long AAudioStream_getFramesRead(void) { return 0; } long long AAudioStream_getFramesWritten(void) { return 0; }
F(AAudioStream_getSampleRate) F(AAudioStream_getSharingMode) F(AAudioStream_getState) F(AAudioStream_requestFlush) F(AAudioStream_requestPause)
F(AAudioStream_requestStart) F(AAudioStream_requestStop) F(AAudioStream_waitForStateChange) F(AAudioStream_write)
#ifdef __aarch64__
void __arm_za_disable(void) {}
#endif
"""


def run(cmd, **k):
    return subprocess.run(cmd, check=True, **k)


def bench_rs(read):
    """suite.rs without the parts that a version has no code for."""
    out, keep = [], [True]
    for line in open(os.path.join(HERE, "suite.rs")):
        if re.match(r"\s*//\? end$", line):
            keep.pop()
        elif m := re.match(r"\s*//\? (\S+): (.*)$", line):
            keep.append(keep[-1] and m[2] in read(m[1]))
        elif keep[-1]:
            out.append(line)
    text = "".join(out)
    # Versions from before barfoo had demuxers of its own go through another crate.
    return text if "ffmpeg-sys-next" in read("Cargo.toml") else text.replace("use ffmpeg_sys_next::*;", "use ffmpeg_next::ffi::*;")


def source(version, folder):
    if version == ".":
        src = f"cd {shlex.quote(REPO)} && git ls-files -z --cached --others --exclude-standard | xargs -0 tar c"
    else:
        src = f"git -C {shlex.quote(REPO)} archive {version}"
    subprocess.run(["rm", "-rf", folder])
    os.makedirs(folder)
    run(f"({src}) | tar xm -C {shlex.quote(folder)}", shell=True)

    def read(path):
        path = os.path.join(folder, path)
        return open(path).read() if os.path.exists(path) else ""

    def change(path, old, new):
        text = read(path)
        assert text.count(old) == 1, f"{path} of {version} isn't as suite.py expects"
        open(os.path.join(folder, path), "w").write(text.replace(old, new))

    if version == ".":
        # Where clips are cut the decoders are listened in on; only `cut` turns it on, once for each packet.
        change("src/mlp/mod.rs", "    pub fn decode(&mut self, unit: &[u8], out: &mut Vec<i32>) -> Result<usize> {\n",
               "    pub fn decode(&mut self, unit: &[u8], out: &mut Vec<i32>) -> Result<usize> {\n        #[cfg(feature = \"cut\")]\n        crate::suite::tap(unit);\n")
        change("src/dts/mod.rs", "    pub fn decode(&mut self, packet: &[u8], out: &mut Vec<i32>) -> Result<Decoded> {\n",
               "    pub fn decode(&mut self, packet: &[u8], out: &mut Vec<i32>) -> Result<Decoded> {\n        #[cfg(feature = \"cut\")]\n        crate::suite::tap(packet);\n")
        change("Cargo.toml", "[features]\n", "[features]\ncut = []\n")
    main = bench_rs(read)
    if "ffmpeg-next =" not in read("Cargo.toml"):
        # barfoo links to libavcodec alone. Here FFmpeg opens the clips, too.
        change("Cargo.toml", 'features = ["avcodec"]', 'features = ["avcodec", "avformat"]')
    change("src/main.rs", 'Some("play") =>', 'Some("suite") => suite::run(&args[1..]),\n        Some("play") =>')
    if "stdarch_arm_neon" not in read("src/main.rs"):
        text = read("src/main.rs")
        open(os.path.join(folder, "src/main.rs"), "w").write('#![cfg_attr(target_arch = "arm", feature(stdarch_arm_neon_intrinsics))]\n' + text)
    open(os.path.join(folder, "src/main.rs"), "a").write(main)


def build(version, target, cut=False):
    """The program of a version ("." is the working tree) for a target, with suite.rs in it."""
    triple, abi, clang = TARGETS[target]
    name = "now" if version == "." else version
    out = os.path.join(WORK, "bin", f"{name}-{target}" + ("-cut" if cut else ""))
    stamp = hashlib.sha256(open(os.path.join(HERE, "suite.rs"), "rb").read() + open(__file__, "rb").read()).hexdigest()[:8]
    if version != "." and os.path.exists(f"{out}.{stamp}"):
        return out
    os.makedirs(os.path.dirname(out), exist_ok=True)
    folder = os.path.join(WORK, f"src-{name}-{target}")
    source(version, folder)
    deps = os.path.join(WORK, "ffmpeg", abi)
    libs = "avdevice avfilter avformat avcodec swresample swscale avutil"
    # Each version has a build folder of its own, so that they can be built side by side; what they depend on is mostly the same.
    into, new = os.path.join(WORK, f"build-{target}-{name}"), os.path.join(WORK, f"build-{target}-now")
    if not os.path.exists(into) and os.path.exists(new):
        run(["cp", "-a", "--reflink=auto", new, into])
    env = dict(os.environ, FFMPEG_DIR=deps, CARGO_TARGET_DIR=into, RUSTC_BOOTSTRAP="1")
    flags = [f"-L native={deps}/lib"]
    if clang:
        libs += " bluray mp3lame z" + " soxr" * os.path.exists(f"{deps}/lib/libsoxr.a")  # older versions link to libsoxr
        ndk = sorted(glob.glob(HOME + "/Android/ndk/*"))[-1] + "/toolchains/llvm/prebuilt/linux-x86_64"
        cc, stub = f"{ndk}/bin/{clang}26-clang", os.path.join(WORK, f"aaudio-{target}")
        open(stub + ".c", "w").write(AAUDIO)
        run([cc, "-w", "-c", stub + ".c", "-o", stub + ".o"])
        run([f"{ndk}/bin/llvm-ar", "rcs", f"{deps}/lib/libaaudio.a", stub + ".o"])
        t = triple.replace("-", "_")
        args = f"--sysroot={ndk}/sysroot --target={clang}26" + (" '-D_Static_assert(a, b)='" if target == "arm32" else "")
        env |= {f"CC_{t}": cc, f"AR_{t}": f"{ndk}/bin/llvm-ar", f"CARGO_TARGET_{t.upper()}_LINKER": cc, "CARGO_NDK_SYSROOT_PATH": f"{ndk}/sysroot",
                "BINDGEN_EXTRA_CLANG_ARGS": args, "PKG_CONFIG_ALLOW_CROSS": "1"}
        flags += ["-C target-feature=+crt-static", f"-C link-arg={stub}.o", "-C link-arg=-Wl,-Bstatic"]
        cargo = HOME + "/.cargo/bin/cargo"
        env["RUSTC"] = HOME + "/.cargo/bin/rustc"
    else:
        cargo = "cargo"
    flags += ["-C link-arg=-Wl,--allow-multiple-definition", "-C link-arg=-Wl,--start-group"] + [f"-C link-arg=-l{l}" for l in libs.split()]
    flags += ["-C link-arg=-lm", "-C link-arg=-Wl,--end-group", f"--remap-path-prefix={HOME}=~"]
    env["RUSTFLAGS"] = " ".join(flags)
    cmd = [cargo, "build", "--release", "--locked", "--no-default-features", "--target", triple] + (["--features", "cut"] if cut else [])
    log = out + ".log"
    with open(log, "w") as f:
        if subprocess.run(cmd, cwd=folder, env=env, stdout=f, stderr=f).returncode:
            sys.exit(f"{version} for {target} doesn't build, see {log}")
    run(["cp", f"{env['CARGO_TARGET_DIR']}/{triple}/release/barfoo", out])
    open(f"{out}.{stamp}", "w").close()
    print("built", out, flush=True)
    return out


def official(clips):
    """WavPack files of the clips by the official encoder, as few people have such files."""
    os.makedirs(MADE, exist_ok=True)
    work = []
    for c in clips:
        kind, fmt, n = c.rsplit(".", 1)[0].split("-")
        if c.endswith(".flac") and fmt in PCM:
            for m, o in MODES.items():
                work.append((c, f"wvmade-{fmt}-{m}-{n}.wv", o))
                if fmt in HYBRID:
                    work.append((c, f"hyb-{fmt}-{m}-{n}.wv", o + [f"-b{HYBRID[fmt]}"]))
                    work.append((c, f"hybc-{fmt}-{m}-{n}.wv", o + [f"-b{HYBRID[fmt]}", "-c"]))
        if c.endswith(".dff"):
            work += [(c, f"wvmade-dsd{fmt}-fast-{n}.wv", []), (c, f"wvmade-dsd{fmt}-high-{n}.wv", ["-h"])]

    def make(w):
        clip, out, options = w
        if not os.path.exists(f"{MADE}/{out}"):
            src = f"{CLIPS}/{clip}"
            if clip.endswith(".flac"):
                src = f"{MADE}/{out}.wav"
                bits = "s16le" if "-16." in clip else "s24le"
                run(["ffmpeg", "-v", "error", "-y", "-i", f"{CLIPS}/{clip}", "-c:a", "pcm_" + bits, src])
            run(["wavpack", "-q", "-y", *options, src, "-o", f"{MADE}/{out}"], stderr=subprocess.DEVNULL)
            if clip.endswith(".flac"):
                os.remove(src)
        return out

    with concurrent.futures.ThreadPoolExecutor(6) as pool:
        return list(pool.map(make, work))


def jobs():
    """(kind, clip, whether the first version is run beside the new one)"""
    clips = [l.split("\t")[0] for l in open(LIST) if l.strip() and not l.startswith("#")]
    out = []
    for c in clips:
        kind, fmt, n = c.rsplit(".", 1)[0].split("-")
        if kind == "dsd":
            out += [(k, c, True) for k in ("encdsdfast", "encdsdhigh")] if fmt in ("64.2ch", "64.6ch") else []
            continue
        out.append(("wv" if kind == "wvreal" else kind, c, False))
        if kind == "thd" and fmt == "24.48.8ch":
            out += [("atmos-7.1.4", c, True), ("atmos-headphones", c, True)]
        if kind == "flac" and fmt in ENCODE:
            out += [(f"encflac{l}", c, True) for l in (0, 5, 8)] + [(f"encwv{q}", c, True) for q in range(5 if fmt in HYBRID else 4)]
            if fmt in HYBRID:
                out += [(f"{k}{q}", c, True) for k in ("enchyb", "enchybc") for q in range(4)]
    for c in official(clips):
        out.append(("wvc", c, True) if c.startswith("hybc") else ("wv", c, False))
    return out


class Machine:
    """Where a program is run: here, "ssh:user@host" or "adb"."""
    def __init__(self, where):
        self.where = where
        self.folder = "/data/local/tmp/barfoo-suite" if where == "adb" else "/tmp/barfoo-suite" if where == "here" else "barfoo-suite"

    def sh(self, script, **k):
        cmd = {"here": ["sh", "-c", script], "adb": ["adb", "shell", script]}.get(self.where) or ["ssh", "-o", "BatchMode=yes", self.where[4:], script]
        return subprocess.run(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, text=True, **k).stdout

    def send(self, files):
        self.sh(f"mkdir -p {self.folder}")
        there = dict(l.rsplit(" ", 1) for l in self.sh(f"cd {self.folder} && stat -c '%n %s' *").splitlines())
        files = [f for f in files if there.get(os.path.basename(f)) != str(os.path.getsize(f)) or "/bin/" in f or f.endswith(".tsv")]
        if not files:
            return
        if self.where == "here":
            run(["cp", *files, self.folder])
        elif self.where == "adb":
            run(["adb", "push", *files, self.folder], stdout=subprocess.DEVNULL)
        else:
            run(["scp", "-q", "-o", "BatchMode=yes", *files, f"{self.where[4:]}:{self.folder}/"])


def write_jobs(all_jobs, folder, tag=""):
    """A list for each version"""
    def first(kind):
        return next(v for k, v in FIRST.items() if kind.startswith(k))

    paths = []
    for v in ["now", *dict.fromkeys(first(k) for k, _, both in all_jobs if both)]:
        paths.append(f"{folder}/{v}{tag}.tsv")
        with open(paths[-1], "w") as f:
            f.writelines(f"{k}\t{c}\n" for k, c, both in all_jobs if v == "now" or both and first(k) == v)
    return paths


def time_on(a):
    all_jobs = [j for j in jobs() if not a.only or re.match(a.only, j[0])]
    m = Machine(a.where)
    versions = ["now", *dict.fromkeys(v for k, v in FIRST.items() if any(j[2] and j[0].startswith(k) for j in all_jobs))]
    clips = sorted({j[1] for j in all_jobs})
    files = [f"{CLIPS}/{c}" if os.path.exists(f"{CLIPS}/{c}") else f"{MADE}/{c}" for c in clips]
    files += [f + "c" for f in files if os.path.basename(f).startswith("hybc")]
    tag = a.tag or a.target
    files += write_jobs(all_jobs, WORK, f".{tag}") + [f"{WORK}/bin/{v}-{a.target}" for v in versions]
    m.send(files)
    m.sh(f"cd {m.folder} && chmod 755 *-{a.target}")
    if a.send_only:
        return
    names = dict(c.split("=") for c in a.cores.split(","))
    os.makedirs(RESULTS, exist_ok=True)

    def one(core):
        out = f"{RESULTS}/{tag}.{names[core]}.tsv"
        pin = f"taskset {1 << int(core):x}" if a.where == "adb" else f"taskset -c {core}"
        # The first versions by turns with the new one: each before and after it.
        firsts = [v for v in versions if v != "now"]
        order = firsts + ["now"] + firsts
        script = f"cd {m.folder} && mkdir -p out-{core} && export HOME=$PWD/out-{core} TMPDIR=$PWD/out-{core} && " + "; ".join(
            f"echo '= {v}'; {pin} ./{v}-{a.target} suite run {v}.{tag}.tsv . {a.seconds} 2>/dev/null" for v in order)
        text = m.sh(script)
        with open(out, "w") as f:
            f.write(text)
        lines = [l for l in text.splitlines() if "\t" in l]
        bad = [l for l in lines if "\terror\t" in l or l.endswith("DIFFERS")]
        print(f"{names[core]}: {len(lines)} lines, {len(bad)} bad", *bad[:12], sep="\n  ", flush=True)

    groups = [g.split("=")[0] for g in a.cores.split(",")]
    with concurrent.futures.ThreadPoolExecutor(len(groups) if a.together else 1) as pool:
        list(pool.map(one, groups))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    s = p.add_subparsers(dest="what", required=True)
    b = s.add_parser("build", help="the new version, and the first ones of what FFmpeg can't do")
    b.add_argument("target", choices=TARGETS)
    b.add_argument("versions", nargs="*", default=[".", *dict.fromkeys(FIRST.values())])
    b.add_argument("--cut", action="store_true", help="the program that choose.py cuts clips with")
    t = s.add_parser("time")
    t.add_argument("target", choices=TARGETS)
    t.add_argument("where", help="here, adb or ssh:user@host")
    t.add_argument("cores", help="number=name, with commas between")
    t.add_argument("--tag", help="the results' name, if not the target's")
    t.add_argument("--seconds", type=float, default=0.15, help="for each decoder and clip, at least")
    t.add_argument("--only", help="kinds of jobs, a regular expression")
    t.add_argument("--together", action="store_true", help="all cores at the same time")
    t.add_argument("--send-only", action="store_true")
    w = s.add_parser("source", help="each version's sources with suite.rs in them, and the jobs, to build elsewhere")
    w.add_argument("folder")
    a = p.parse_args()
    if a.what == "source":
        for v in [".", *dict.fromkeys(FIRST.values())]:
            source(v, f"{a.folder}/{'now' if v == '.' else v}")
        write_jobs(jobs(), a.folder)
    elif a.what == "build":
        if "." in a.versions:
            build(".", a.target, a.cut)
        with concurrent.futures.ThreadPoolExecutor(3) as pool:
            list(pool.map(lambda v: build(v, a.target), [v for v in a.versions if v != "."]))
    else:
        time_on(a)
