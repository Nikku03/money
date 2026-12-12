"""Experiment 18, part E: the sealed box with only LINKS inside (the person's earlier work, read on 2026-12-12:
"Each node ... becomes a qubit, each edge becomes a controlled-Z gate ... No amplitudes stored, just the graph",
entanglement across a cut = the rank over GF(2) of the block of the link table between the two sides, and
"Massively entangled, zero computational advantage").

Inside this box there is no list of amplitudes at all: only which neuron is linked to which (one row of bits a
neuron). Every neuron starts 'mixed' (both sub-neurons lit, plus) and every link is a sign rule between two
neurons (a minus when both are 1). The state this stands for has all 2^n arrangements lit equally, and the sign of
an arrangement is minus when an odd number of links have both ends at 1.
The door is the same as seal_lib's: `run` (steps, then measure; here the only steps allowed after the links are
mixing steps on chosen neurons, i.e. the choice of how each neuron is measured) and `judge`; everything else is
refused. Measuring is worked out with whole-number bit arithmetic (the rules below), never with 2^n numbers:
   neurons measured plainly give random bits; for the mixed ones, every set R of mixed neurons in which each has
   an even number of links to the others obeys:  parity of R's outcomes  =  (links inside R) + (outcomes of the
   plainly measured neurons linked to R an odd number of times), mod 2;  everything else is random.
DELIVERING sign and amplitude of every arrangement from outside: learn the secret links through the door. Mix one
neuron, measure the rest plainly: its outcome is the parity of its linked neighbours' outcomes. About n + 20 such
measurements pin down that neuron's links (equations over 0/1). With all links known, the sign of ANY arrangement
is the parity of its links with both ends at 1, and every amplitude's size is 2^(-n/2).

DECLARED before the runs (2026-12-12):
 E1  the same public links (12 neurons, 2 random rings laid over each other) through this box and through the full
     list worked out in the open: six ways of measuring (all plain, all mixed, four random halves), 200,000
     measurements each. D4 'same thing from outside': the spread of the counts around the full list's chances is
     between 0.75 and 1.3 of what chance alone gives in all six, and no outcome appears that the full list
     forbids.
 E2  secret links on 64, 256 and 1,000 sealed neurons (about 4 links a neuron). Learn every neuron's links from
     outside; the box counts the wrong ones and checks the delivered sign of 1,000 random arrangements. D5 'sign
     and amplitude of every arrangement delivered': no wrong link and no wrong sign at every size. Also printed:
     the entanglement across a random half-and-half cut (the GF(2) rank, the person's measure), the measurements
     used, and what the full list would need.
 To be said beside it whatever comes out: this is the family of states a normal computer handles easily (that is
 why 1,000 fit); the person found the same ("zero computational advantage"). A step outside the family is refused
 by this inside. What I expect: D4 and D5 hold."""
import sys, time, json, random, numpy as np, multiprocessing as mp
def rings(n, k, rnd):
    """Links: k random rings through all n neurons laid over each other (a pair linked twice is not linked)."""
    rows = [0] * n
    for _ in range(k):
        p = list(range(n)); rnd.shuffle(p)
        for a, b in zip(p, p[1:] + p[:1]): rows[a] ^= 1 << b; rows[b] ^= 1 << a
    return rows
def par(x): return x.bit_count() & 1
def links_inside(rows, R): return sum((rows[u] & R).bit_count() for u in range(len(rows)) if R >> u & 1) // 2
def gf2_rank(vecs):
    basis = {}
    for v in vecs:
        while v:
            l = v.bit_length() - 1
            if l in basis: v ^= basis[l]
            else: basis[l] = v; break
    return len(basis)
def plan(rows, A):
    """For the mixed set A: the rules its outcomes obey, in a form that can be sampled. Returns (maskA, rules, pivots)
    with each rule (R, constant bit, mask of plainly measured neurons, pivot)."""
    n = len(rows); mA = sum(1 << u for u in A); basis = {}; kernel = []
    for u in A:
        r, combo = rows[u] & mA, 1 << u
        while r:
            l = r.bit_length() - 1
            if l in basis: r ^= basis[l][0]; combo ^= basis[l][1]
            else: basis[l] = (r, combo); break
        if not r: kernel.append(combo)
    cons = []
    for R in kernel:
        m = 0
        for u in range(n):
            if R >> u & 1: m ^= rows[u] & ~mA
        cons.append([R, links_inside(rows, R) & 1, m])
    red = {}
    for R, c0, m in cons:
        while R:
            l = R.bit_length() - 1
            if l in red: R ^= red[l][0]; c0 ^= red[l][1]; m ^= red[l][2]
            else: red[l] = [R, c0, m]; break
        assert R, 'rules not independent'
    for l in sorted(red):                                   # clear every pivot from the other rules
        for l2 in red:
            if l2 != l and red[l2][0] >> l & 1: red[l2][0] ^= red[l][0]; red[l2][1] ^= red[l][1]; red[l2][2] ^= red[l][2]
    return mA, [(v[0], v[1], v[2], l) for l, v in red.items()], sum(1 << l for l in red)
def _serve(door, n):
    rnd = random.SystemRandom(); secret = {}; plans = {}
    def parse(recipe):
        st = recipe[0]
        if st[0] == 'links': rows = list(st[1]); key = ('pub', tuple(rows))
        elif st[0] == 'secret_links':
            if st[1] not in secret: secret[st[1]] = rings(n, st[2], rnd)
            rows = secret[st[1]]; key = ('sec', st[1])
        else: raise ValueError('this inside only knows links')
        A = []
        for s in recipe[1:]:
            if s[0] != 'h' or s[1] in A: raise ValueError('this inside only knows links and how each neuron is measured; that step needs the full list of amplitudes')
            A.append(s[1])
        return rows, tuple(sorted(A)), key
    while True:
        try: msg = door.recv()
        except EOFError: break
        try:
            if msg[0] == 'run':
                rows, A, key = parse(msg[1]); shots = msg[2]
                if (key, A) not in plans: plans[(key, A)] = plan(rows, A)
                mA, rules, piv = plans[(key, A)]; full = (1 << n) - 1; out = {}
                for _ in range(shots):
                    r = rnd.getrandbits(n); z = r & ~mA & full; s = r & mA & ~piv
                    for R, c0, m, l in rules:
                        if c0 ^ par(z & m) ^ par(s & R): s |= 1 << l
                    o = z | s; out[o] = out.get(o, 0) + 1
                door.send(out)
            elif msg[0] == 'judge':
                rows, _, _ = parse(msg[1]); ans = list(msg[2]); wrong = sum((a ^ b).bit_count() for a, b in zip(rows, ans)) // 2; bad = 0
                for _ in range(1000):
                    x = rnd.getrandbits(n); bad += (links_inside(rows, x) ^ links_inside(ans, x)) & 1
                p = list(range(n)); rnd.shuffle(p); mA = sum(1 << u for u in p[:n // 2])
                door.send(dict(links=sum(r.bit_count() for r in rows) // 2, wrong_links=wrong, signs_checked=1000, wrong_signs=bad, cut_entanglement=gf2_rank([rows[u] & ~mA for u in p[:n // 2]]), cut_most=n // 2))
            elif msg[0] == 'close': break
            else: door.send('refused')
        except Exception as e: door.send(f'refused ({e})')
class LinkBox:
    """The handle outside: a pipe and the number of neurons."""
    def __init__(s, n): ctx = mp.get_context('spawn'); s.n = n; s._door, far = ctx.Pipe(); s._p = ctx.Process(target=_serve, args=(far, n), daemon=True); s._p.start(); far.close(); s.shots = 0
    def ask(s, *msg): s._door.send(msg); return s._door.recv()
    def run(s, recipe, shots):
        r = s.ask('run', list(recipe), int(shots)); s.shots += int(shots)
        if isinstance(r, str): raise RuntimeError(r)
        return r
    def judge(s, recipe, rows): return s.ask('judge', list(recipe), list(rows))
    def close(s):
        try: s._door.send(('close',))
        except Exception: pass
        s._p.join(2)
def learn(box, recipe, n, extra=20):
    """Every neuron's links, from measurements alone."""
    rows = []
    for i in range(n):
        basis = {}; bit = 1 << i
        while len(basis) < n - 1:
            for o in box.run(list(recipe) + [('h', i)], n - 1 - len(basis) + extra):
                z, s = o & ~bit, o >> i & 1
                while z:
                    l = z.bit_length() - 1
                    if l in basis: z ^= basis[l][0]; s ^= basis[l][1]
                    else: basis[l] = (z, s); break
                assert z or not s, 'the outcomes contradict each other'
        row = 0
        for l in sorted(basis):
            v, s = basis[l]
            if s ^ par(v & row): row |= 1 << l
        rows.append(row)
    return rows
if __name__ == '__main__':
    from seal_lib import open_state
    rnd = random.Random(7); n = 12; rows = rings(n, 2, rnd); edges = [(a, b) for a in range(n) for b in range(a) if rows[a] >> b & 1]; box = LinkBox(n); N = 200000; ok4 = True
    print(f"E1 the same public links ({n} neurons, {len(edges)} links) through the links-only box and through the full list in the open; {N:,} measurements each way of measuring")
    pats = [[], list(range(n))] + [sorted(rnd.sample(range(n), 6)) for _ in range(4)]
    for A in pats:
        st = [('h', q) for q in range(n)] + [('cz', a, b) for a, b in edges] + [('h', q) for q in A]; p = np.abs(open_state(st, n)) ** 2; c = box.run([('links', rows)] + [('h', q) for q in A], N)
        obs = np.array([c.get(x, 0) for x in range(1 << n)]); use = p * N >= 5; forb = int(obs[p < 1e-12].sum()); chi = float((((obs - p * N) ** 2 / (p * N))[use]).sum() / max(use.sum() - 1, 1)); good = 0.75 < chi < 1.3 and forb == 0; ok4 &= good
        print(f"   mixed neurons {A if A else 'none'}: outcomes the full list allows {int((p > 1e-12).sum()):5d}; spread {chi:.2f}; forbidden outcomes seen {forb}  {'ok' if good else 'NOT ok'}", flush=True)
    r = box.ask('run', [('links', rows), ('ry', 0, 0.3)], 10); print(f"   a step outside the family (a small turn of one neuron): {r}"); box.close()
    print(f"   D4 same thing from outside: {'holds' if ok4 else 'fails'}")
    print("E2 secret links on sealed neurons: learn them from outside, then the sign of any arrangement follows"); ok5 = True; res = {}
    for n in (64, 256, 1000):
        t = time.time(); box = LinkBox(n); rec = [('secret_links', 0, 2)]; got = learn(box, rec, n); j = box.judge(rec, got); good = j['wrong_links'] == 0 and j['wrong_signs'] == 0; ok5 &= good; res[n] = dict(j, shots=box.shots)
        print(f"   {n:5d} neurons: {j['links']} links, wrong {j['wrong_links']}; delivered sign wrong in {j['wrong_signs']} of {j['signs_checked']} random arrangements; measurements used {box.shots:,}; "
              f"entanglement across a half cut {j['cut_entanglement']} of at most {j['cut_most']} ({100 * j['cut_entanglement'] / j['cut_most']:.1f}%); inside: {n} rows of {n} bits; a full list would be 2^{n} numbers  ({time.time() - t:.0f}s)", flush=True)
        box.close()
    print(f"   D5 sign and amplitude of every arrangement delivered: {'holds' if ok5 else 'fails'}")
    print('RESULT ' + json.dumps(dict(D4=bool(ok4), D5=bool(ok5), sizes=res)))
