"""What the loops of src/soxr/x86.rs compute, as the functions of the same names in fft.rs do: `p` is `pd` for f64 or `ps` for f32. Registers: `rsi`
is where a batch is read, `rdi` where it goes, `rdx` the table, `r11` constants and places for what the registers don't hold."""
from sched import Graph

class C:
    def __init__(s, r, i): s.r, s.i = r, i

# Constants that every loop has beside its table: whether differences are made as `2 * a - (a + b)`, which saves a copy.
TWO = [False]

class Make(Graph):
    def __init__(g, p):
        super().__init__(p)
        g.one = g.const('r11 + 0')
        if TWO[0]: g.two = g.const('r11 + 32')
    def turned(g, z, t): return C(g.nmadd(z.i, t, z.r), g.madd(z.r, t, z.i))
    two = None
    def other(g, a, y, otherwise):
        """What is as far on the other side of `a` as `y`: takes no copy of `a`."""
        return g.msub(a, g.two, y) if g.two else otherwise()
    def both(g, z, c, a):
        r, i = g.madd(z.r, c, a.r), g.madd(z.i, c, a.i)
        return C(r, i), C(g.other(a.r, r, lambda: g.nmadd(z.r, c, a.r)), g.other(a.i, i, lambda: g.nmadd(z.i, c, a.i)))
    def back(g, z, c, t): return C(g.mul(g.madd(z.i, t, z.r), c), g.mul(g.nmadd(z.r, t, z.i), c))
    def cadd(g, a, b): return C(g.add(a.r, b.r), g.add(a.i, b.i))
    def csub(g, a, b): return C(g.sub(a.r, b.r), g.sub(a.i, b.i))
    def sub_i(g, a, b): return C(g.add(a.r, b.i), g.sub(a.i, b.r))
    def add_i(g, a, b): return C(g.sub(a.r, b.i), g.add(a.i, b.r))
    def scaled(g, a, k): return C(g.mul(a.r, k), g.mul(a.i, k))
    def times(g, z, kr, ki): return C(g.msub(z.r, kr, g.mul(z.i, ki)), g.madd(z.r, ki, g.mul(z.i, kr)))
    def times_add(g, z, kr, ki, a): return C(g.nmadd(z.i, ki, g.madd(z.r, kr, a.r)), g.madd(z.r, ki, g.madd(z.i, kr, a.i)))
    def times_conj_add(g, z, kr, ki, a): return C(g.madd(z.i, ki, g.madd(z.r, kr, a.r)), g.nmadd(z.r, ki, g.madd(z.i, kr, a.i)))
    def split(g, x, w):
        c1, t1, c2, t2 = w
        p0, p1 = g.both(g.turned(x[2], t2), c2, x[0])
        q0, q1 = g.both(g.turned(x[3], t2), c2, x[1])
        y0, y1 = g.both(g.turned(q0, t1), c1, p0)
        u = g.turned(q1, t1)
        r, i = g.nmadd(u.i, c1, p1.r), g.madd(u.r, c1, p1.i)
        return [y0, y1, C(r, i), C(g.other(p1.r, r, lambda: g.madd(u.i, c1, p1.r)), g.other(p1.i, i, lambda: g.nmadd(u.r, c1, p1.i)))]
    def merge(g, y, w):
        c1, t1, c2, t2, c3, t3 = w
        p0, d0 = g.cadd(y[0], y[1]), g.csub(y[0], y[1])
        p1, d1 = g.cadd(y[2], y[3]), g.csub(y[2], y[3])
        return [g.cadd(p0, p1), g.back(g.sub_i(d0, d1), c1, t1), g.back(g.csub(p0, p1), c2, t2), g.back(g.add_i(d0, d1), c3, t3)]
    def turn4(g, m):
        if g.p == 'pd':
            a, b = g.shuf('vunpcklpd', m[0], m[1]), g.shuf('vunpckhpd', m[0], m[1])
            c, d = g.shuf('vunpcklpd', m[2], m[3]), g.shuf('vunpckhpd', m[2], m[3])
            return [g.shuf('vperm2f128', a, c, 0x20), g.shuf('vperm2f128', b, d, 0x20), g.shuf('vperm2f128', a, c, 0x31), g.shuf('vperm2f128', b, d, 0x31)]
        a, b = g.shuf('vunpcklps', m[0], m[1]), g.shuf('vunpckhps', m[0], m[1])
        c, d = g.shuf('vunpcklps', m[2], m[3]), g.shuf('vunpckhps', m[2], m[3])
        return [g.shuf('vunpcklpd', a, c), g.shuf('vunpckhpd', a, c), g.shuf('vunpcklpd', b, d), g.shuf('vunpckhpd', b, d)]
    def turn(g, m):
        r, i = g.turn4([x.r for x in m]), g.turn4([x.i for x in m])
        return [C(a, b) for a, b in zip(r, i)]
    def halves(g, v, c2, t2):
        p0, p1 = g.both(g.turned(v[2], t2), c2, v[0])
        q0, q1 = g.both(g.turned(v[3], t2), c2, v[1])
        return p0, p1, q0, q1
    # A block of 16, or two: `z` is the register that has the first.
    def sixteen(g, z, at):
        if g.p == 'pd': return [C(g.load(f'{z} + {at + 64 * q}'), g.load(f'{z} + {at + 64 * q + 32}')) for q in range(4)]
        def one(o): return g.insert(g.low(f'{z} + {at + o}'), f'{z} + {at + o + 128}')
        return [C(one(o), one(o + 32)) for o in (0, 16, 64, 80)]
    def store_quarters(g, x, z, at):
        for q in range(4):
            for v, o in ((x[q].r, 0), (x[q].i, 32)):
                if g.p == 'pd': g.store(v, f'{z} + {at + 64 * q + o}')
                else:
                    a = at + (0, 16, 64, 80)[q] + o
                    g.store_low(v, f'{z} + {a}'); g.store_high(v, f'{z} + {a + 128}')
    def store_pairs(g, m, z, at):
        if g.p == 'pd':
            s = [g.shuf('vperm2f128', m[0], m[1], 0x20), g.shuf('vperm2f128', m[2], m[3], 0x20), g.shuf('vperm2f128', m[0], m[1], 0x31), g.shuf('vperm2f128', m[2], m[3], 0x31)]
        else:
            a, b, c, d = g.shuf('vunpcklpd', m[0], m[1]), g.shuf('vunpckhpd', m[0], m[1]), g.shuf('vunpcklpd', m[2], m[3]), g.shuf('vunpckhpd', m[2], m[3])
            s = [g.shuf('vperm2f128', a, c, 0x20), g.shuf('vperm2f128', a, c, 0x31), g.shuf('vperm2f128', b, d, 0x20), g.shuf('vperm2f128', b, d, 0x31)]
        for k, v in enumerate(s): g.store(v, f'{z} + {at + 64 * k}')
    def load_pairs(g, z, at):
        o = lambda k: f'{z} + {at + k}'
        if g.p == 'pd': return [g.insert(g.low(o(a)), o(a + 128)) for a in (0, 16, 64, 80)]
        two = lambda a: g.insert(g.low(o(a)), o(a + 64))
        a, b, c, d = two(0), two(128), two(16), two(144)
        return [g.shuf('vunpcklpd', a, b), g.shuf('vunpckhpd', a, b), g.shuf('vunpcklpd', c, d), g.shuf('vunpckhpd', c, d)]

class Table:
    """Constants one after another: vectors, or one number for all lanes where there is one group."""
    def __init__(s, g, reg): s.g, s.reg, s.at = g, reg, 0
    def vector(s): s.at += 32; return s.g.const(f'{s.reg} + {s.at - 32}')
    def each(s):
        if s.g.p == 'ps': return s.vector()
        s.at += 8; return s.g.const(f'{s.reg} + {s.at - 8}', cast=True)

def filter_down(p):
    g = Make(p); t = Table(g, 'rdx')
    pairs = []
    for k in range(2):
        v = g.turn(g.split(g.sixteen('rsi', 256 * k), [t.each() for _ in range(4)]))
        c2, t2 = t.vector(), t.vector()
        p0, p1, q0, q1 = g.halves(v, c2, t2)
        h, kr, ki = t.vector(), t.vector(), t.vector()
        y0 = g.times_add(q0, kr, ki, g.scaled(p0, h))
        h, kr, ki = t.vector(), t.vector(), t.vector()
        y1 = g.times_add(q1, kr, ki, g.scaled(p1, h))
        pairs += [g.cadd(y0, y1), g.back(g.csub(y0, y1), c2, t2)]
    x = g.merge(g.turn(pairs), [t.vector() for _ in range(6)])
    g.store_pairs([a.r for a in x], 'rdi', 0)
    g.store_pairs([a.i for a in x], 'rdi', 32)
    return g, [('rsi', 512), ('rdi', 256), ('rdx', t.at)]

def eaches(t, n):
    """`n` constants a block, filled up to a whole vector."""
    c = [t.each() for _ in range(n)]
    t.at = (t.at + 31) // 32 * 32
    return c

def filter(p):
    g = Make(p); t = Table(g, 'rdx')
    w = eaches(t, 6)
    v = g.turn(g.split(g.sixteen('rsi', 0), w[:4]))
    c2, t2 = t.vector(), t.vector()
    p0, p1, q0, q1 = g.halves(v, c2, t2)
    s, kr, ki = t.vector(), t.vector(), t.vector()
    a0, b0 = g.times_add(q0, kr, ki, g.scaled(p0, s)), g.times_conj_add(p0, kr, ki, g.scaled(q0, s))
    s, kr, ki = t.vector(), t.vector(), t.vector()
    a1, b1 = g.times_add(q1, kr, ki, g.scaled(p1, s)), g.times_conj_add(p1, kr, ki, g.scaled(q1, s))
    x = [g.cadd(a0, a1), g.cadd(b0, b1), g.back(g.csub(a0, a1), c2, t2), g.back(g.csub(b0, b1), c2, t2)]
    g.store_quarters(g.merge(g.turn(x), w), 'rsi', 0)
    return g, [('rsi', 256), ('rdx', t.at)]

def filter_up(p):
    g = Make(p); t = Table(g, 'rdx')
    w = [t.vector() for _ in range(4)]
    r, i = g.load_pairs('rsi', 0), g.load_pairs('rsi', 32)
    pairs = g.turn(g.split([C(a, b) for a, b in zip(r, i)], w))
    for k in range(2):
        c2, t2 = t.vector(), t.vector()
        x0, x1 = g.both(g.turned(pairs[2 * k + 1], t2), c2, pairs[2 * k])
        s0, s1 = t.vector(), t.vector()
        a, d = g.both(x1, s1, g.scaled(x0, s0))
        q0 = g.times(x0, t.vector(), t.vector())
        q1 = g.times(x1, t.vector(), t.vector())
        x = [a, g.cadd(q0, q1), g.back(d, c2, t2), g.back(g.csub(q0, q1), c2, t2)]
        g.store_quarters(g.merge(g.turn(x), eaches(t, 6)), 'rdi', 256 * k)
    return g, [('rsi', -256), ('rdi', -512), ('rdx', t.at)]

LOOPS = {'filter': filter, 'filter_down': filter_down, 'filter_up': filter_up}
