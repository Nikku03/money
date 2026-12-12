"""The sealed box (experiment 18): neurons nobody can look into, 'just like a qubit'.

The person (2026-12-12): "change the neuron to opaque, no one can know what is going on, just like a qubit,
neither you, nor computer, no one. make it happen and also make a way for big neuron to deliver the answer with
sign and amplitude."

What can and cannot be done on a normal computer, said first: the numbers of the state have to exist somewhere in
the machine; nothing can change that. What can be done is to SEAL them. Here the state lives in a separate
process (its own memory). The program outside holds only a pipe to it, and through that pipe exactly these
requests are served; everything else is answered 'refused':
   run     carry out a list of steps and MEASURE: the answer is which arrangement came out, how many times.
           Measuring is random (the chance of an arrangement is its amplitude squared) and it uses the state up.
   judge   take a delivered answer and say how far it is from the truth (three summary numbers; the truth
           itself never leaves). Only for testing.
There is no request that returns an amplitude, a sign, a copy of the state or the box's random numbers. The box's
randomness comes from the operating system and is not reproducible. A 'secret' state is drawn inside the box and
is known to nobody outside, the author of this file included.

Units are 2-state; a 'big neuron' (4 sub-neurons) is two of them read together. An arrangement is a whole number:
bit q is the state of unit q.

Steps (tuples): ('h', q) mix; ('x', q) flip; ('z', q); ('sdg', q); ('ry', q, angle); ('cx', a, b); ('cz', a, b);
('phase', x, units) flip the sign of arrangement x of those units; ('neg',) flip every sign;
('c', q, step) do the step only where unit q is 1; ('measure', q) measure one unit in the middle (it collapses);
('secret', k, m) the box's own secret state number k on units 0..m-1; ('load', name) a state the box works out
itself inside (here 'water': the ground state of small water). The last two only as the first step.

DELIVERING sign and amplitude from measurements alone (the functions at the bottom; they use `run` only):
   size      how often an arrangement comes out gives its amplitude's size: sqrt(count / shots)
   pair      the relative sign of two arrangements: a few steps make the two differ in one unit only, a mixing
             step on that unit makes them interfere, and the two outcomes then come out with chances that differ
             by 2 * a * b. Same signs add up, opposite signs cancel: interference used as the read-out.
   signed    for a state made by a known list of steps: a helper unit decides whether the steps are carried out
             ('Hadamard test'); the helper's two outcomes differ by exactly the signed amplitude.
These are standard quantum-computing read-outs; nothing here is new to science."""
import os, numpy as np, multiprocessing as mp
ONE = {'h': np.array([[1, 1], [1, -1]]) / np.sqrt(2), 'x': np.array([[0., 1], [1, 0]]), 'z': np.diag([1., -1]), 'sdg': np.diag([1, -1j])}
def ry(t): return np.array([[np.cos(t / 2), -np.sin(t / 2)], [np.sin(t / 2), np.cos(t / 2)]])
def _apply(psi, n, G, t, ctl):
    v = psi.reshape((2,) * n); idx = [slice(None)] * n
    for c in ctl: idx[n - 1 - c] = 1
    rem = [u for u in range(n - 1, -1, -1) if u not in ctl]; ax = rem.index(t); v[tuple(idx)] = np.moveaxis(np.tensordot(G, v[tuple(idx)], axes=(1, ax)), 0, ax)
def _do(psi, n, step, ctl=()):
    op = step[0]
    if op == 'c': _do(psi, n, step[2], ctl + (step[1],))
    elif op in ONE: _apply(psi, n, ONE[op], step[1], ctl)
    elif op == 'ry': _apply(psi, n, ry(step[2]), step[1], ctl)
    elif op == 'cx': _apply(psi, n, ONE['x'], step[2], ctl + (step[1],))
    elif op == 'cz': _apply(psi, n, ONE['z'], step[2], ctl + (step[1],))
    elif op in ('phase', 'neg'):
        v = psi.reshape((2,) * n); idx = [slice(None)] * n
        for c in ctl: idx[n - 1 - c] = 1
        if op == 'phase':
            for j, u in enumerate(step[2]): idx[n - 1 - u] = (step[1] >> j) & 1
        v[tuple(idx)] = -v[tuple(idx)]
    else: raise ValueError(f"unknown step {op}")
def open_state(recipe, n):
    """The state of a PUBLIC list of steps, worked out in the open (anyone who knows the steps can). For checks."""
    psi = np.zeros(1 << n, dtype=complex); psi[0] = 1
    for st in recipe: _do(psi, n, st)
    return psi
def water_rule():
    """Small water's energy rule as Pauli strings (public knowledge; only the state is sealed)."""
    from mol2_lib import molecule, WATER
    from keep_lib import pauli_strings
    h, eri, ec, mf, _, nel = molecule(WATER(), 'sto-3g'); C = mf.mo_coeff
    # An orbital's overall sign is arbitrary and came out differently from run to run, so the box and the outside held
    # different (equivalent) rules. Fix it: the first sizeable coefficient of every orbital is made positive ('first
    # sizeable', not 'largest': the two hydrogens tie in size with opposite signs in some orbitals).
    sg = np.array([np.sign(col[np.argmax(np.abs(col) > 0.3 * np.abs(col).max())]) for col in C.T])
    h = h * np.outer(sg, sg); eri = eri * np.einsum('i,j,k,l->ijkl', sg, sg, sg, sg); S, c = pauli_strings(h, eri, ec); return S, c, (h, eri, ec, nel)
def rule_parts(S, c):
    """The rule grouped by which units it flips: {flip mask: the number each arrangement is multiplied by}.
    String column j is unit n-1-j. The part with flip mask 0 is each arrangement's own energy."""
    n = S.shape[1]; idx = np.arange(1 << n); w = 1 << np.arange(n - 1, -1, -1); parts = {}
    for s, cc in zip(S, c):
        xm = int(((s == 1) | (s == 2)) @ w); zm = int(((s == 2) | (s == 3)) @ w); ny = int((s == 2).sum()); assert ny % 2 == 0
        t = idx & zm; par = np.zeros(1 << n, dtype=np.int64)
        while t.any(): par ^= t & 1; t >>= 1
        parts[xm] = parts.get(xm, 0) + cc * (1j ** ny).real * (1 - 2 * par)
    return parts
def _water_state():
    """Small water's lowest-energy state as 2^14 numbers. The solver starts from the Hartree-Fock arrangement (the
    lowest-energy arrangement with five up and five down electrons), so it stays among the neutral molecule's
    arrangements; from a random start it once returned another state (caught by seal_check.py). The energy is
    checked against PySCF's exact one before the state is accepted."""
    from scipy.sparse.linalg import LinearOperator, eigsh
    from pyscf import fci
    S, c, (h, eri, ec, nel) = water_rule(); parts = rule_parts(S, c); n = S.shape[1]; N = 1 << n; idx = np.arange(N)
    up = sum(((idx >> (n - 1 - j)) & 1) for j in range(0, n, 2)); dn = sum(((idx >> (n - 1 - j)) & 1) for j in range(1, n, 2)); ok = (up == nel[0]) & (dn == nel[1])
    v0 = np.zeros(N); v0[np.where(ok)[0][np.argmin(parts[0][ok])]] = 1
    def mv(v):
        v = np.asarray(v).reshape(-1); out = np.zeros(N)
        for xm, d in parts.items(): out[idx ^ xm] += d * v
        return out
    e, v = eigsh(LinearOperator((N, N), matvec=mv, dtype=float), k=1, which='SA', tol=1e-11, v0=v0, ncv=40); ex = fci.direct_spin1.FCI().kernel(h, eri, len(h), nel, ecore=ec)[0]
    assert abs(e[0] - ex) < 1e-8, (e[0], ex)
    return v[:, 0] / np.linalg.norm(v[:, 0])
LOADERS = {'water': _water_state}
def _serve(door, n):
    rng = np.random.default_rng(int.from_bytes(os.urandom(16), 'little')); secrets = {}; loaded = {}; idx = np.arange(1 << n)
    def prepare(recipe):
        psi = np.zeros(1 << n, dtype=complex); psi[0] = 1; steps = list(recipe)
        if steps and steps[0][0] in ('secret', 'load'):
            st = steps.pop(0)
            if st[0] == 'secret':
                if st[1:] not in secrets: v = rng.normal(size=1 << st[2]); secrets[st[1:]] = v / np.linalg.norm(v)
                vec = secrets[st[1:]]
            else:
                if st[1] not in loaded: loaded[st[1]] = LOADERS[st[1]]()
                vec = loaded[st[1]]
            psi[:] = 0; psi[:len(vec)] = vec
        return psi, steps
    def read_key(read): return sum(((idx >> u) & 1) << j for j, u in enumerate(read))
    while True:
        try: msg = door.recv()
        except EOFError: break
        try:
            if msg[0] == 'run':
                _, recipe, shots, read = msg; read = list(range(n)) if read is None else list(read); key = read_key(read)
                if any(st[0] == 'measure' for st in recipe):                      # measuring in the middle: one run at a time
                    assert shots <= 20000; out = {}
                    for _ in range(shots):
                        psi, steps = prepare(recipe); rec = []
                        for st in steps:
                            if st[0] == 'measure':
                                p1 = float((np.abs(psi[(idx >> st[1]) & 1 == 1]) ** 2).sum()); b = int(rng.random() < p1); psi[(idx >> st[1]) & 1 != b] = 0; psi /= np.linalg.norm(psi); rec.append(b)
                            else: _do(psi, n, st)
                        p = np.abs(psi) ** 2; x = int(key[rng.choice(1 << n, p=p / p.sum())]); k = (tuple(rec), x); out[k] = out.get(k, 0) + 1
                    door.send(out)
                else:
                    psi, steps = prepare(recipe)
                    for st in steps: _do(psi, n, st)
                    p = np.bincount(key, weights=np.abs(psi) ** 2, minlength=1 << len(read)); cnt = rng.multinomial(shots, p / p.sum()); nz = np.nonzero(cnt)[0]
                    door.send({int(k): int(cnt[k]) for k in nz})
            elif msg[0] == 'judge':
                _, recipe, answer, floor, m = msg; psi, steps = prepare(recipe)
                for st in steps: _do(psi, n, st)
                truth = psi[:1 << m]; assert np.abs(truth.imag).max() < 1e-9 and abs(np.linalg.norm(truth) - 1) < 1e-9; truth = truth.real
                xs = np.array(sorted(answer)); got = np.array([answer[int(x)] for x in xs]); sg = 1.0 if got @ truth[xs] >= 0 else -1.0; err = got - sg * truth[xs]; big = np.abs(truth[xs]) > floor
                rest = np.ones(1 << m, dtype=bool); rest[xs] = False
                door.send(dict(delivered=len(xs), worst=float(np.abs(err).max()), rms=float(np.sqrt((err ** 2).mean())), counted=int(big.sum()), wrong_signs=int((np.sign(got[big]) != np.sign(sg * truth[xs][big])).sum()),
                               largest_not_delivered=float(np.abs(truth[rest]).max()) if rest.any() else 0.0))
            elif msg[0] == 'close': break
            else: door.send('refused')
        except Exception as e: door.send(f'refused ({type(e).__name__}: {e})')
class Box:
    """The handle the outside world holds: a pipe and the number of units. No numbers of the state are in it."""
    def __init__(s, units):
        ctx = mp.get_context('spawn')              # a fresh process, not a fork: a fork made after the chemistry library had started its threads hung
        s.units = units; s._door, far = ctx.Pipe(); s._p = ctx.Process(target=_serve, args=(far, units), daemon=True); s._p.start(); far.close(); s.shots = 0
    def ask(s, *msg): s._door.send(msg); return s._door.recv()
    def run(s, recipe, shots, read=None):
        r = s.ask('run', list(recipe), int(shots), read); s.shots += int(shots)
        if isinstance(r, str): raise RuntimeError(r)
        return r
    def judge(s, recipe, answer, floor, m): return s.ask('judge', list(recipe), dict(answer), floor, m)
    def close(s):
        try: s._door.send(('close',))
        except Exception: pass
        s._p.join(2)
# ---- delivering sign and amplitude from measurements alone ----
def size(counts, x, shots): return float(np.sqrt(counts.get(x, 0) / shots))
def pair(box, recipe, r, x, m, shots):
    """2 * a_r * a_x from the interference of the two arrangements (real amplitudes)."""
    bits = [q for q in range(m) if (r ^ x) >> q & 1]; p = bits[0]; base = r if not (r >> p) & 1 else x
    c = box.run(list(recipe) + [('cx', p, q) for q in bits[1:]] + [('h', p)], shots, read=list(range(m))); return (c.get(base, 0) - c.get(base | (1 << p), 0)) / shots
def deliver(box, recipe, m, shots, most=None):
    """Sign and amplitude of the arrangements of units 0..m-1, measured only. The most frequent arrangement is the
    reference (its sign is called plus: the overall sign of a state cannot be known and does not matter); every
    other one is read by interference with it. `most`: only the `most` most frequent arrangements."""
    c = box.run(recipe, shots, read=list(range(m))); order = sorted(c, key=lambda x: -c[x]); r = order[0]; ar = size(c, r, shots); xs = order[1:most] if most else [x for x in range(1 << m) if x != r]
    out = {r: ar}
    for x in xs: out[x] = pair(box, recipe, r, x, m, shots) / (2 * ar)
    return out
def signed(box, recipe, x, m, shots):
    """The signed amplitude of arrangement x in the state made by a known list of steps; unit m is the helper."""
    steps = [('h', m)] + [('c', m, st) for st in recipe] + [('c', m, ('x', q)) for q in range(m) if x >> q & 1] + [('h', m)]
    c = box.run(steps, shots, read=[m]); return (c.get(0, 0) - c.get(1, 0)) / shots
def search_steps(m, marked, rounds, stop_after_flip=False):
    """The search of experiments 1-5 as steps. With stop_after_flip the last thing done is the marking flip."""
    units = list(range(m)); allh = [('h', q) for q in units]; st = list(allh)
    for _ in range(rounds): st += [('phase', marked, units)] + allh + [('neg',), ('phase', 0, units)] + allh
    return st + ([('phase', marked, units)] if stop_after_flip else [])
def energy(box, S, c, shots, rng):
    """Small water's energy from measurements of the sealed state only. A quarter of the shots are plain
    measurements (they give every arrangement's own energy at once); the rest go to the flipping strings, each
    picked with a chance in proportion to its weight and measured after turning its units."""
    n = S.shape[1]; w = 1 << np.arange(n - 1, -1, -1); flips = ((S == 1) | (S == 2)); isz = ~flips.any(1); NZ = shots // 4 if rng is not None else shots / 4
    cnt = box.run([('load', 'water')], NZ); arr = np.array(list(cnt)); k = np.array([cnt[int(a)] for a in arr]); ez = 0.0
    for s, cc in zip(S[isz], c[isz]):
        zm = int((s == 3) @ w); t = arr & zm; par = np.zeros(len(arr), dtype=np.int64)
        while t.any(): par ^= t & 1; t >>= 1
        ez += cc * float(((1 - 2 * par) * k).sum()) / NZ
    So, co = S[~isz], c[~isz]; lam = float(np.abs(co).sum()); tot = 0.0
    ni = rng.multinomial(shots - NZ, np.abs(co) / lam) if rng is not None else (shots - NZ) * np.abs(co) / lam      # rng None: the exact split, only for the check
    for s, cc, nn in zip(So, co, ni):
        if nn == 0: continue
        units = [n - 1 - j for j in range(n) if s[j]]; steps = [('load', 'water')]
        for j in range(n):
            if s[j] == 1: steps.append(('h', n - 1 - j))
            elif s[j] == 2: steps += [('sdg', n - 1 - j), ('h', n - 1 - j)]
        got = box.run(steps, int(nn) if rng is not None else nn, read=units); tot += np.sign(cc) * sum(v * (1 - 2 * (bin(o).count('1') & 1)) for o, v in got.items())
    return ez + lam * tot / (shots - NZ)
