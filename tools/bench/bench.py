#!/usr/bin/env python3
"""Tests barfoo, or compares the speed of two versions, on another x86-64 Linux machine over ssh. See README.md."""
import argparse, hashlib, math, os, re, shlex, subprocess, sys, tempfile, threading

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
WORK = os.path.join(REPO, "target", "bench")
JOBS = os.path.expanduser("~/.config/barfoo/bench-jobs.tsv")
# What a job does, by the first part of its name; those that write files come before those that read them.
KINDS = {"enc": "encode", "encdsd": "encodedsd", "dst": "dst"}
SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5"]


def run(cmd, **k):
    return subprocess.run(cmd, check=True, **k)


def flags():
    home = os.path.expanduser("~")
    return dict(os.environ, RUSTFLAGS=f"{os.environ.get('RUSTFLAGS', '')} --remap-path-prefix={home}=~".strip())


def cargo(folder, what):
    env = dict(flags(), CARGO_TARGET_DIR=os.path.join(WORK, "build"))
    p = run(["cargo", *what, "--release", "--locked", "--no-default-features", "--message-format=json"],
            cwd=folder, env=env, stdout=subprocess.PIPE, text=True)
    return re.findall(r'"executable":"([^"]+)"', p.stdout)[-1]


def build(version):
    """The program of a version ("." is the working tree) with bench.rs in it."""
    if version == ".":
        name, src = "tree", f"cd {shlex.quote(REPO)} && git ls-files -z --cached --others --exclude-standard | xargs -0 tar c"
    else:
        name = run(["git", "-C", REPO, "rev-parse", "--short", version + "^{commit}"], stdout=subprocess.PIPE, text=True).stdout.strip()
        src = f"git -C {shlex.quote(REPO)} archive {name}"
    with open(os.path.join(HERE, "bench.rs"), "rb") as f, open(__file__, "rb") as g:
        tool = hashlib.sha256(f.read() + g.read()).hexdigest()[:8]
    out = os.path.join(WORK, f"barfoo-{name}")
    if version != "." and os.path.exists(out) and os.path.exists(f"{out}.{tool}"):
        return name, out
    folder = os.path.join(WORK, "src")
    subprocess.run(["rm", "-rf", folder])
    os.makedirs(folder)
    run(f"({src}) | tar xm -C {shlex.quote(folder)}", shell=True)

    def read(path):
        path = os.path.join(folder, path)
        return open(path).read() if os.path.exists(path) else ""

    bench, keep = [], True
    for line in open(os.path.join(HERE, "bench.rs")):
        if m := re.match(r"\s*//\? (?:end|(\S+): (.*))$", line):
            keep = not m[1] or m[2] in read(m[1])
        elif keep:
            bench.append(line)
    main = read("src/main.rs")
    at = 'Some("play") =>'
    assert main.count(at) == 1, "main.rs isn't as bench.py expects"
    main = main.replace(at, f'Some("speed") => speed::run(&args[1..]),\n        {at}') + "".join(bench)
    open(os.path.join(folder, "src/main.rs"), "w").write(main)
    mask = read("src/convert.rs").replace("\nfn channel_mask", "\npub fn channel_mask")
    open(os.path.join(folder, "src/convert.rs"), "w").write(mask)
    print(f"building {name}", flush=True)
    run(["cp", cargo(folder, ["build"]), out])
    open(f"{out}.{tool}", "w").close()
    return name, out


def remote(host, files, script, each=None):
    """Runs a script on the host, in a new folder with the files in it, which goes away afterwards."""
    folder = run([*SSH, host, "mktemp -d /tmp/barfoo-bench.XXXXXX"], stdout=subprocess.PIPE, text=True).stdout.strip()
    assert re.fullmatch(r"/tmp/barfoo-bench\.\w{6}", folder), folder
    try:
        run(["scp", "-q", "-o", "BatchMode=yes", *files, f"{host}:{folder}/"])
        p = subprocess.Popen([*SSH, host, f"cd {folder} && mkdir out home && HOME=$PWD/home TMPDIR=$PWD/out sh -s"],
                             stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        p.stdin.write(script)
        p.stdin.close()
        for line in p.stdout:
            each(line.rstrip("\n")) if each else print(line, end="", flush=True)
        return p.wait()
    finally:
        subprocess.run([*SSH, host, f"rm -rf {folder}"])


def commands(versions, kinds, rounds, passes, core):
    """Old and new by turns, on one core, and in the other order every second round."""
    for r in range(rounds):
        for k in kinds:
            for v in versions if r % 2 == 0 else versions[::-1]:
                env = "BARFOO_ATMOS=7.1.4 " if k == "atmos" else ""
                pin = f"taskset -c {core} " if core is not None else ""
                yield f"echo '= {v} {r} {k}'; {env}{pin}./barfoo-{v} speed {KINDS.get(k, 'decode')} {k}.tsv {passes} out </dev/null 2>/dev/null"


class Results(dict):
    """(version, job) -> its lines, one for each round"""
    def line(self, line):
        if line.startswith("= "):
            self.at = line.split()[1]
        elif "\t" in line:
            f = line.split("\t")
            self.setdefault((self.at, f[0]), []).append(f[1:])


def compare(a):
    jobs = {}
    for l in open(a.jobs):
        if l.strip() and not l.startswith("#"):
            jobs.setdefault(l.split("\t")[0].split("-")[0], []).append(l)
    kinds = [k for k in sorted(jobs, key=lambda k: not k.startswith("enc")) if not a.only or k in a.only.split(",")]
    built = [build(a.old), build(a.new)]
    versions = [n for n, _ in built]
    there, here = Results(), Results()
    with tempfile.TemporaryDirectory(dir=WORK) as t:
        for k in kinds:
            open(f"{t}/{k}.tsv", "w").writelines(jobs[k])
        for _, p in built:
            os.link(p, f"{t}/{os.path.basename(p)}")
        files = [os.path.join(t, f) for f in os.listdir(t)]

        def local():
            os.mkdir(f"{t}/out")
            s = "\n".join(commands(versions[1:], kinds, 1, 1, None))
            for l in run(["sh", "-c", s], cwd=t, stdout=subprocess.PIPE, text=True).stdout.splitlines():
                here.line(l)

        check = threading.Thread(target=local)
        if not a.no_check:
            check.start()

        def show(l):
            there.line(l)
            if l.startswith("= "):
                print(f"\r{l[2:]:40}", end="", file=sys.stderr, flush=True)

        remote(a.host, files, "uptime >&2\n" + "\n".join(commands(versions, kinds, a.rounds, a.passes, a.core)) + "\nuptime >&2\n", show)
        if not a.no_check:
            check.join()
    print(file=sys.stderr)
    return report(versions, there, here, a)


def report(versions, there, here, a):
    old, new = versions
    print(f"Multiples of real time on one core. The change is in cycles. *: the best two rounds differ by over {a.noise}%\n")
    print(f"{'':34}{old:>10}{new:>10}{'change':>9}")
    bad, ratios = 0, {}
    for job in dict.fromkeys(j for _, j in there):
        lines = {v: there.get((v, job), []) for v in versions}
        notes, speed, cost = [], {}, {}
        counted = all(float(l[2]) for ls in lines.values() for l in ls if l[0] != "error")
        for v, ls in lines.items():
            ok = [l for l in ls if l[0] != "error"]
            if len(ok) < len(ls):
                notes.append(f"{v}: {next(l[1] for l in ls if l[0] == 'error')}")
            if ok:
                speed[v] = max(float(l[1]) for l in ok)
                c = [float(l[2]) if counted else 1 / float(l[1]) for l in ok]
                cost[v] = min(c)
                # How far the second best round is from the best.
                if len(c) > 1 and sorted(c)[1] > min(c) * (1 + a.noise / 100):
                    notes.append("*")
        sums = {l[0] for ls in lines.values() for l in ls if l[0] != "error"}
        if len(sums) > 1:
            notes.append("OUTPUT DIFFERS between the versions")
        mine = here.get((new, job))
        if mine and lines[new] and mine[0][0] != lines[new][0][0]:
            notes.append("OUTPUT DIFFERS from this machine's")
        change = ""
        if len(cost) == 2:
            r = cost[old] / cost[new]
            ratios.setdefault(job.split("-")[0], []).append(r)
            change = f"{(r - 1) * 100:+.1f}%"
            if r < 1 - a.noise / 100:
                notes.append("SLOWER")
        bad += any(n.isupper() or "DIFFERS" in n for n in notes) or (new not in speed)
        cells = "".join(f"{speed[v]:10.1f}" if v in speed else f"{'-':>10}" for v in versions)
        print(f"{job:34}{cells}{change:>9}  {', '.join(dict.fromkeys(notes))}")
    print()
    for k, r in ratios.items():
        print(f"{k:34}{'':20}{(math.exp(sum(map(math.log, r)) / len(r)) - 1) * 100:+8.1f}%  mean of {len(r)}")
    print(f"\n{bad} to look at" if bad else "\nnothing slower, all output the same")
    return bad > 0


def test(a):
    os.makedirs(WORK, exist_ok=True)
    print("building the tests", flush=True)
    exe = cargo(REPO, ["test", "--no-run"])
    name = os.path.basename(exe)
    args = shlex.join(a.args)
    # (A test looks for Cargo.toml where it runs.)
    return remote(a.host, [exe, os.path.join(REPO, "Cargo.toml")], f"./{name} --test-threads {a.threads} {args} </dev/null > log 2>&1; r=$?\n"
                  "grep -E 'FAILED|panicked|SIG' -A3 log | head -60; tail -n 3 log; exit $r\n")


p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--host", default=os.environ.get("BENCH_HOST"), help="as ssh knows it (or BENCH_HOST)")
s = p.add_subparsers(dest="what", required=True)
c = s.add_parser("compare", help="time two versions by turns")
c.add_argument("old", help="a commit")
c.add_argument("new", nargs="?", default=".", help="a commit; the working tree if left out")
c.add_argument("--jobs", default=JOBS)
c.add_argument("--only", help="kinds of jobs, with commas between")
c.add_argument("--rounds", type=int, default=4)
c.add_argument("--passes", type=int, default=2, help="timed passes in each round")
c.add_argument("--core", type=int, default=2)
c.add_argument("--noise", type=float, default=2, help="per cent that count as noise")
c.add_argument("--no-check", action="store_true", help="don't compare the output with this machine's")
t = s.add_parser("test", help="run the test suite there")
t.add_argument("--threads", type=int, default=16)
t.add_argument("args", nargs="*", help="for the test program, for example dst::")
a = p.parse_args()
if not a.host:
    p.error("say which machine: --host or BENCH_HOST")
sys.exit(compare(a) if a.what == "compare" else test(a))
