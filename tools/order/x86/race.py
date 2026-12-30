"""Looks for the best order of a loop of src/soxr/x86.rs on this processor. See ../README.md.

race.py time                          the loops as they are in the source
race.py find <loop> <pd|ps> [seconds] a better order, printed as it goes into the source"""
import json, os, random, re, subprocess, sys, tempfile, time
import loops
from sched import schedule, allocate
HERE = os.path.dirname(os.path.abspath(__file__))
SOURCE = os.path.join(HERE, '..', '..', '..', 'src', 'soxr', 'x86.rs')
CORE = os.environ.get('CORE', '2')
BATCHES = 16
NAMES = {'rsi': 'a', 'rdi': 'b', 'rdx': 't', 'r11': 's'}

def make(loop, p, genes):
    """The lines that `genes` lead to, how many places they take in memory, and the registers' steps."""
    loops.TWO[0] = genes['two']
    g, steps = loops.LOOPS[loop](p)
    rnd, one = random.Random(genes['seed']), random.Random(genes['seed'] + 1)
    noise = [rnd.random() for _ in g.ops]
    for k, v in genes['set'].items(): noise[int(k) % len(noise)] = v
    g.ones(lambda i: genes['set'].get(str(500 + i), one.random()) < genes['ones'])
    lines, places = allocate(g, schedule(g, noise, genes['noise'], genes['weights'], genes['limit']), 'r11')
    return lines, places, dict(steps)

def race(made, folder):
    """The least cycles a batch of each."""
    out = []
    for i, (lines, _, steps) in enumerate(made):
        # Loops that go backwards begin at the last batch.
        back = [f'add {r}, {-n * (BATCHES - 1)}' for r, n in steps.items() if n < 0]
        keep = [f'xmmword ptr [rsp + {16 * k}]' for k in range(10)]
        text = [f'.p2align 5', f'c{i}:', 'push rsi', 'push rdi', 'sub rsp, 168', *(f'vmovups {m}, xmm{6 + k}' for k, m in enumerate(keep)), 'mov rsi, rcx', 'mov rdi, rcx',
            'mov r11, r9', *back, '.p2align 4', '2:', *lines, *(f'add {r}, {n}' for r, n in steps.items()), 'dec r8', 'jnz 2b', *(f'vmovups xmm{6 + k}, {m}' for k, m in enumerate(keep)),
            'vzeroupper', 'add rsp, 168', 'pop rdi', 'pop rsi', 'ret']
        out.append('std::arch::global_asm!(' + ', '.join(f'"{l}"' for l in text) + ');')
    out.append('extern "win64" {' + ' '.join(f'fn c{i}(z: *mut u8, table: *const u8, batches: usize, beside: *mut u8);' for i in range(len(made))) + '}')
    out.append(f'const BATCHES: usize = {BATCHES};\nstatic ALL: &[unsafe extern "win64" fn(*mut u8, *const u8, usize, *mut u8)] = &[' + ', '.join(f'c{i}' for i in range(len(made))) + '];')
    out.append(open(os.path.join(HERE, 'time.rs')).read())
    source, program = os.path.join(folder, 'race.rs'), os.path.join(folder, 'race.exe')
    open(source, 'w').write('\n'.join(out))
    subprocess.run(['rustc', '-O', '-A', 'warnings', '-o', program, source], check=True)
    return [float(x) for x in subprocess.run([program, CORE], check=True, capture_output=True, text=True).stdout.split()]

def present():
    """The loops in the source: names and what `make` gives."""
    text = open(SOURCE, encoding='utf-8').read()
    for m in re.finditer(r'^looped! \{ (\w+): \w+, (-?\d+), (-?\d+), (\d+),\n(.*?)^\}', text, re.M | re.S):
        lines = '; '.join(re.findall(r'"(.*)"', m[5]))
        for r, n in NAMES.items(): lines = lines.replace('{%s}' % n, r)
        yield m[1], (lines.split('; '), 0, {'rsi': int(m[2]), 'rdi': int(m[3]), 'rdx': int(m[4])})

def printed(loop, p, made):
    """As the source has it."""
    lines, places, steps = made
    assert places <= 8, 'x86.rs has room for eight places'
    rows = ['']
    for l in lines:
        l = re.sub(r'(?:[xy]mmword|[dq]word) ptr \[(\w+) \+ (\d+)\]', lambda m: '[{%s}%s]' % (NAMES[m[1]], f' + {m[2]}' if m[2] != '0' else ''), l)
        if len(rows[-1]) + 2 + len(l) > 150: rows.append('')
        rows[-1] += ('; ' if rows[-1] else '') + l
    print(f"looped! {{ {loop}_{p}: {'f64' if p == 'pd' else 'f32'}, {steps['rsi']}, {steps.get('rdi', 0)}, {steps['rdx']},")
    for r in rows: print(f'    "{r}"')
    print('}')

def find(loop, p, seconds, folder):
    rnd = random.Random()
    def fresh():
        return {'seed': rnd.randrange(1 << 30), 'set': {}, 'noise': rnd.choice([0, 2, 5, 10, 20, 40]), 'weights': [1, rnd.choice([0, 1, 3, 6])],
            'limit': rnd.choice([12, 13, 14, 15, 16, 18, 20]), 'ones': rnd.choice([0, 0, .2, .4, .5, .6]), 'two': rnd.random() < .5}
    def child(a):
        b = json.loads(json.dumps(a))
        for _ in range(rnd.choice([1, 2, 4, 8, 16])): b['set'][str(rnd.randrange(1000))] = rnd.random()
        if rnd.random() < .15: b['noise'] = max(1, b['noise'] * rnd.choice([.7, 1.4]))
        if rnd.random() < .1: b['limit'] = max(11, b['limit'] + rnd.choice([-1, 1]))
        return b
    pool, end, now = [], time.time() + seconds, [m for n, m in present() if n == f'{loop}_{p}']
    while time.time() < end:
        genes = [g for _, g in pool[:12]]
        genes += [child(rnd.choice(genes[:6])) for _ in range(90 if genes else 0)]
        genes += [fresh() for _ in range(120 - len(genes))]
        times = race([make(loop, p, g) for g in genes] + now, folder)
        pool = sorted(zip(times, genes), key=lambda x: x[0])
        print(f'{pool[0][0]:.1f} cycles a batch, in the source {times[-1]:.1f}', file=sys.stderr, flush=True)
    printed(loop, p, make(loop, p, pool[0][1]))

if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as folder:
        if sys.argv[1:2] == ['time']:
            all = list(present())
            for (name, _), t in zip(all, race([m for _, m in all], folder)): print(f'{name:>16} {t:6.1f} cycles a batch')
        elif sys.argv[1:2] == ['find'] and len(sys.argv) > 3: find(sys.argv[2], sys.argv[3], float((sys.argv[4:] or [480])[0]), folder)
        else: raise SystemExit(__doc__)
