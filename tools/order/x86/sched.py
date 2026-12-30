"""Loops as graphs of what they compute, put in an order and given registers."""

# Latency and ports of a Broadwell, by kind.
KINDS = {'load': (5, 'm'), 'cast': (5, 'm'), 'add': (3, '1'), 'mul': (3, '01'), 'fma': (5, '01'), 'shuf': (1, '5'), 'lane': (3, '5'), 'blend': (1, '015'),
         'insert': (4, 'm'), 'store': (1, 's')}

class Value:
    def __init__(s, op=None, mem=None, cast=False):
        s.op, s.mem, s.cast, s.uses = op, mem, cast, []

class Op:
    def __init__(s, kind, name, src, extra=''):
        s.kind, s.name, s.src, s.extra = kind, name, src, extra
        s.dst = None if kind == 'store' else Value(s)
        for v in src: v.uses.append(s)

class Graph:
    def __init__(s, suffix):
        s.ops, s.p, s.consts = [], suffix, {}
    def op(s, *a, **k):
        o = Op(*a, **k); s.ops.append(o); return o.dst
    one = None
    def ones(s, choose):
        """Additions become products by one where `choose` says so: these have two ports."""
        for i, o in enumerate(s.ops):
            if o.kind == 'add' and s.one and choose(i):
                o.kind, o.name = 'fma', 'vfmadd' if o.name == 'vadd' else 'vfmsub'
                o.src = [o.src[0], s.one, o.src[1]]; s.one.uses.append(o)
    # Constants stay in memory and may be loaded again at any time.
    def const(s, mem, cast=False):
        if mem not in s.consts: s.consts[mem] = Value(mem=mem, cast=cast)
        return s.consts[mem]
    def load(s, mem): return Value(mem=mem)
    def low(s, mem): return s.op('load', 'vmovups', [], mem)
    def insert(s, a, mem): return s.op('insert', 'vinsertf128', [a], mem)
    def add(s, a, b): return s.op('add', 'vadd', [a, b])
    def sub(s, a, b): return s.op('add', 'vsub', [a, b])
    def mul(s, a, b): return s.op('mul', 'vmul', [a, b])
    def madd(s, a, b, c): return s.op('fma', 'vfmadd', [a, b, c])
    def nmadd(s, a, b, c): return s.op('fma', 'vfnmadd', [a, b, c])
    def msub(s, a, b, c): return s.op('fma', 'vfmsub', [a, b, c])
    def shuf(s, name, a, b, imm=''): return s.op('lane' if '128' in name else 'shuf', name, [a, b], imm)
    def store(s, v, mem): s.op('store', 'vmovups', [v], mem)
    def store_high(s, v, mem): s.op('store', 'vextractf128', [v], mem)
    def store_low(s, v, mem): s.op('store', 'low', [v], mem)

def schedule(g, rnd, noise, weights, limit):
    """List scheduling on an ideal machine that starts what is ready, the longest way from the end first."""
    ops = g.ops
    depth = {}
    for o in reversed(ops):
        d = max((depth[u] for u in o.dst.uses), default=0) if o.dst else 0
        depth[o] = d + KINDS[o.kind][0]
    pri = {o: depth[o] * weights[0] + w * noise for o, w in zip(ops, rnd)}
    waiting = {o: sum(1 for v in o.src if v.op) for o in ops}
    left = {}
    for o in ops:
        for v in o.src: left[v] = left.get(v, 0) + 1
    at = {o: 0 for o in ops}
    ready = [o for o in ops if not waiting[o]]
    order, cycle, live, busy = [], 0, set(), {}
    while ready:
        issued, ports = 0, {'0': 1, '1': 1, '5': 1, 'm': 2, 's': 1}
        while issued < 4:
            best, bp = None, None
            for o in ready:
                if at[o] > cycle: continue
                port = next((p for p in KINDS[o.kind][1] if ports[p]), None)
                if port is None: continue
                frees = sum(1 for v in set(o.src) if v in live and left[v] == o.src.count(v))
                grows = (1 if o.dst else 0) - frees
                p = pri[o] - weights[1] * grows * max(0, len(live) - limit + 4)
                if len(live) + grows > limit and grows > 0: p -= 1000
                if best is None or p > bp: best, bp, bport = o, p, port
            if best is None or bp < -500 and any(at[o] <= cycle + 8 for o in ready if o is not best and (0 if o.dst is None else 1) - sum(1 for v in set(o.src) if v in live and left[v] == o.src.count(v)) <= 0): break
            o = best
            ports[bport] -= 1
            if KINDS[o.kind][1] != 'm' and any(v.mem for v in o.src) and ports['m']: ports['m'] -= 1
            issued += 1
            order.append(o); ready.remove(o)
            for v in o.src:
                left[v] -= 1
                if not left[v]: live.discard(v)
            if o.dst:
                live.add(o.dst)
                for u in o.dst.uses:
                    waiting[u] -= 1
                    at[u] = max(at[u], cycle + KINDS[o.kind][0])
                    if not waiting[u]: ready.append(u)
        cycle += 1
    assert len(order) == len(ops), (len(order), len(ops))
    return order

def allocate(g, order, spill, regs=16):
    """Registers for an order: what is wanted last gives way. Returns the lines, and how many places in memory they take beside `spill`."""
    p = g.p
    uses = {}
    for i, o in enumerate(order):
        for v in o.src: uses.setdefault(v, []).append(i)
    reg, holder, slot, free_slots, slots = {}, {}, {}, [], [0]
    lines, free = [], list(range(regs))
    def nxt(v, i):
        for u in uses.get(v, []):
            if u >= i: return u
        return 1 << 30
    def drop(v):
        r = reg.pop(v); del holder[r]; free.append(r)
    def take(i, keep):
        if not free:
            # Constants cost no store: they go a little sooner.
            v = max((v for v in reg if v not in keep), key=lambda v: nxt(v, i) * (1.0 if v.mem or v in slot else 0.9))
            if nxt(v, i) < 1 << 30 and not v.mem and v not in slot:
                if free_slots: s = free_slots.pop()
                else: s = slots[0]; slots[0] += 1
                slot[v] = s
                lines.append(f'vmovaps ymmword ptr [{spill} + {64 + 32 * s}], ymm{reg[v]}')
            drop(v)
        return free.pop(0)
    def where(v):
        return f'ymmword ptr [{v.mem}]' if v.mem else f'ymmword ptr [{spill} + {64 + 32 * slot[v]}]'
    def bring(v, i, keep):
        if v in reg: return
        r = take(i, keep)
        reg[v] = r; holder[r] = v
        if v.mem and v.cast: lines.append(f"vbroadcasts{p[1]} ymm{r}, {'qword' if p == 'pd' else 'dword'} ptr [{v.mem}]")
        elif v.mem: lines.append(f'vmovups ymm{r}, {where(v)}')
        else: lines.append(f'vmovaps ymm{r}, {where(v)}')
    for i, o in enumerate(order):
        src = o.src
        dies = [v for v in dict.fromkeys(src) if nxt(v, i + 1) == 1 << 30]
        # One operand may come from memory.
        can = {'add': [0, 1] if o.name == 'vadd' else [1], 'mul': [0, 1], 'fma': [0, 1, 2], 'shuf': [1], 'lane': [1], 'blend': [1]}.get(o.kind, [])
        out = [k for k in range(len(src)) if src[k] not in reg]
        fold = None
        for k in sorted(out, key=lambda k: -nxt(src[k], i + 1)):
            v = src[k]
            if k in can and not (v.mem and v.cast) and src.count(v) == 1 and (nxt(v, i + 1) - i > 30 or nxt(v, i + 1) == 1 << 30 or not free):
                # An FMA needs a register to write: not all others may be wanted later.
                fold = k; break
        for k in range(len(src)):
            if k != fold: bring(src[k], i, src)
        r = lambda k: f'ymm{reg[src[k]]}'
        m = where(src[fold]) if fold is not None else None
        if o.kind == 'store':
            if o.name == 'low': lines.append(f'vmovups xmmword ptr [{o.extra}], xmm{reg[src[0]]}')
            elif o.name == 'vextractf128': lines.append(f'vextractf128 xmmword ptr [{o.extra}], {r(0)}, 1')
            else: lines.append(f'vmovups ymmword ptr [{o.extra}], {r(0)}')
            for v in dies: drop(v) if v in reg else None
            continue
        if o.kind == 'load':
            d = take(i, src); lines.append(f'vmovups xmm{d}, xmmword ptr [{o.extra}]')
        elif o.kind == 'fma':
            cand = [k for k in range(3) if k != fold and src[k] in dies and src.count(src[k]) == 1]
            if cand:
                k = 2 if 2 in cand else cand[0]
                d = reg[src[k]]; del reg[src[k]]; del holder[d]
            else:
                k = next(k for k in (2, 0, 1) if k != fold)
                d = take(i, src); lines.append(f'vmovaps ymm{d}, {r(k)}')
            others = [j for j in range(3) if j != k]
            if k == 2:
                a, b = others
                if fold == a: a, b = b, a
                lines.append(f'{o.name}231{p} ymm{d}, {r(a)}, {m if fold == b else r(b)}')
            else:
                b = 1 - k
                if fold == b: lines.append(f'{o.name}132{p} ymm{d}, {r(2)}, {m}')
                else: lines.append(f'{o.name}213{p} ymm{d}, {r(b)}, {m if fold == 2 else r(2)}')
            for v in dies:
                if v in reg: drop(v)
            reg[o.dst] = d; holder[d] = o.dst
            for v in dies:
                if v in slot: free_slots.append(slot.pop(v))
            continue
        else:
            names = [r(k) if k != fold else m for k in range(len(src))]
            if fold == 0: names = names[::-1]
            texts = names
            for v in dies:
                if v in reg: drop(v)
            d = take(i, src)
            suffix = p if o.kind in ('add', 'mul') else ''
            tail = (', ' + (f'xmmword ptr [{o.extra}], 1' if o.kind == 'insert' else str(o.extra))) if o.extra != '' else ''
            lines.append(f"{o.name}{suffix} ymm{d}, {', '.join(texts)}{tail}")
        for v in dies:
            if v in reg: drop(v)
            if v in slot: free_slots.append(slot.pop(v))
        reg[o.dst] = d; holder[d] = o.dst
    return lines, slots[0]
