"""WavPack's predictors when encoding: src/wavpack/arm/ahead.rs."""
import os, race, sched, source
from sched import Op
SRC = os.path.dirname(os.path.abspath(__file__)) + '/../../src/'
# x0 the frame, x1 the end, x2 where the residual goes, x3 the state, w4 w5 the weights, w6 the delta, x7 511, w8 w9 the channels'
# last samples, w10 w11 those before, x12 the frame a delay goes back to. `term` is WavPack's, 2 standing for 1 to 8; two frames.
def make(term, n):
    ops = []; o = lambda *a: ops.append(Op(*a))
    for f in range(2):
        # the registers of the last samples, those before, and where this frame's go
        a, b = (('8', '9'), ('10', '11')) if f == 0 else (('10', '11'), ('8', '9'))
        two = term > 8 or term < 0
        X = [f'w{b[c]}' if two else f'<x{f}{c}:w>' for c in range(n)]; XX = [x.replace('w', 'x', 1) if two else x.replace(':w', ':x') for x in X]
        xn = [f'r{b[c]}' if two else f't_x{f}{c}' for c in range(n)]
        P = []; ps = []
        def signs(c, set_flags):
            k = f'{f}{c}'
            if set_flags: o(f'cmp {P[c]}, #0', ps[c], 'flags')
            o(f'cneg <s{k}:w>, w6, mi', 'flags', f't_s{k}'); o(f'csel <s{k}:w>, <s{k}:w>, wzr, ne', f'flags t_s{k}', f't_s{k}')
        def load():
            if n == 2: o(f'ldp {X[0]}, {X[1]}, [x0, #{8*f}]', 'rx0', f'{xn[0]} {xn[1]}', 3, 'l')
            else: o(f'ldr {X[0]}, [x0, #{8*f}]', 'rx0', xn[0], 3, 'l')
        if term in (17, 18):
            for c in range(n):
                k = f'{f}{c}'; P.append(f'<p{k}:w>'); ps.append(f't_p{k}')
                if term == 17:
                    o(f'sub <p{k}:w>, w{a[c]}, w{b[c]}', f'r{a[c]} r{b[c]}', f't_p{k}'); o(f'adds <p{k}:w>, <p{k}:w>, w{a[c]}', f't_p{k} r{a[c]}', f't_p{k} flags'); signs(c, False)
                else:
                    o(f'add <p{k}:w>, w{a[c]}, w{a[c]}, lsl #1', f'r{a[c]}+1', f't_p{k}'); o(f'sub <p{k}:w>, <p{k}:w>, w{b[c]}', f't_p{k} r{b[c]}', f't_p{k}')
                    o(f'asr <p{k}:w>, <p{k}:w>, #1', f't_p{k}', f't_p{k}', 2); signs(c, True)
            load()
        elif term == 2:
            P = [f'<p{f}{c}:w>' for c in range(n)]; ps = [f't_p{f}{c}' for c in range(n)]
            if n == 2: o(f'ldp {P[0]}, {P[1]}, [x12, #{8*f}]', 'rx12', ' '.join(ps), 3, 'l')
            else: o(f'ldr {P[0]}, [x12, #{8*f}]', 'rx12', ps[0], 3, 'l')
            load()
            for c in range(n): signs(c, True)
        else:
            # What each is predicted from: the other's last sample, or its present one
            load()
            P = [f'w{a[1]}' if term != -2 else X[1], f'w{a[0]}' if term != -1 else X[0]]; ps = [f'r{a[1]}' if term != -2 else xn[1], f'r{a[0]}' if term != -1 else xn[0]]
            for c in range(n): signs(c, True)
        for c in range(n):
            k = f'{f}{c}'; w = 4 + c
            o(f'add <e{k}:x>, x7, {XX[c]}, lsl #10', f'{xn[c]}+1', f't_e{k}')
            o(f'smsubl <e{k}:x>, {P[c]}, w{w}, <e{k}:x>', f'{ps[c]} r{w} t_e{k}', f't_e{k}', 3, 'M')
            o(f'lsr <y{k}:x>, <e{k}:x>, #10', f't_e{k}', f't_y{k}', 2)
            o(f'cmp <y{k}:w>, #0', f't_y{k}', 'flags')
            o(f'cneg <s{k}:w>, <s{k}:w>, lt', f'flags t_s{k}', f't_s{k}'); o(f'csel <s{k}:w>, <s{k}:w>, wzr, ne', f'flags t_s{k}', f't_s{k}')
            o(f'add w{w}, w{w}, <s{k}:w>', f'r{w} t_s{k}', f'r{w}')
            if term < 0:
                o(f'cmp w{w}, #1024', f'r{w}', 'flags'); o(f'csel w{w}, w{w}, w13, lt', f'flags r{w}', f'r{w}')
                o(f'cmn w{w}, #1024', f'r{w}', 'flags'); o(f'csel w{w}, w{w}, w14, gt', f'flags r{w}', f'r{w}')
        if n == 2: o(f'stp <y{f}0:w>, <y{f}1:w>, [x2, #{8*f}]', f't_y{f}0 t_y{f}1', '', 1, 'P')
        else: o(f'str <y{f}0:w>, [x2, #{8*f}]', f't_y{f}0', '', 1, 's')
    return ops
SAVE = [('x19','x20'),('x21','x22')]
BEFORE = ['stp x19, x20, [sp, #-32]!','stp x21, x22, [sp, #16]','ldp w4, w5, [x3, #4]','ldr w12, [x3, #12]','ldr w6, [x3]','mov w7, #511','ldp w8, w9, [x0, #-8]','ldp w10, w11, [x0, #-16]','sub x12, x0, x12','mov w13, #1024','mov w14, #-1024','.p2align 5','2:']
NAMES = {17: 'twice', 18: 'thrice', 2: 'far', -1: 'right', -2: 'left', -3: 'crossed'}
class Loop:
    unit = 'a frame'
    def __init__(s, term, n):
        s.term, s.n, s.args, s.make = term, n, (term, n), make
        s.pool = ['x15','x16','x17','x19','x20','x21','x22'] + ['x13','x14']*(term > 0) + ['x12']*(term != 2) + ['x8','x9','x10','x11']*(term == 2)
        s.tail = [Op('add','rx0','rx0'), Op('add','rx2','rx2'), Op('cmp','rx0','flags'), Op('b','flags','')] + [Op('add','rx12','rx12')]*(term == 2)
        s.more = ['add x12, x12, #16']*(term == 2)
    def time(s, texts):
        after = s.more + ['add x0, x0, #16','add x2, x2, #16','cmp x0, x1','b.lo 2b','stp w4, w5, [x3, #4]','ldp x21, x22, [sp, #16]','ldp x19, x20, [sp], #32','ret']
        r = race.race(texts, BEFORE, after, 'static int fr[4400],to[4400];struct S{int d,w[2],b;};', 'for(int i=0;i<4400;i++)fr[i]=(i*7919%4001)-2000;struct S s={2,{300,200},24}', 'FN(fr+32,fr+32+2048,to,&s)')
        return [(a/1024, b/1024) for a, b in r]
    def rust(s, lines): return f'ahead! {{ {NAMES[s.term]}_{s.n}:\n' + ''.join(f'    "{l}"\n' for l in s.more and lines + s.more or lines) + '}\n'
    def present(s):
        t = open(SRC + sched.own('wavpack/arm/ahead.rs', 'wavpack/arm/ahead/a510.rs')).read(); t = t[t.index(f'ahead! {{ {NAMES[s.term]}_{s.n}:'):]
        l = source.literals(t[:t.index('\n}')]); return '\n'.join(l[:-1] if s.more else l)
LOOPS = {f'ahead_{NAMES[t]}_{n}': Loop(t, n) for t in NAMES for n in (2, 1) if n == 2 or t > 0}
