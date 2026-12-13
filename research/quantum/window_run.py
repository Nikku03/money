"""The window machine (experiment 22): keep only the units in play, scratch a unit when it is finished.

The person (2026-12-13): "what if we store something but not everything, like take 20 neurons data we store it,
and then scratch it before moving to next neurons, is it right? can it work?"

It is right when the unit that is scratched is FINISHED (no later step touches it). Then it can be measured there
and then, its outcome written down, and its half of the list thrown away: measuring a finished unit early gives
the same chances as measuring it at the end (a known rule; in the literature qubit reuse, or sweeping a line with
a window). A unit that has not been touched yet needs no room either. So the list covers only the units in play.
The machine below takes any list of steps (ry: a small turn; cz: a link; h: a mixing step), brings a unit in at
its first step, measures and scratches it after its last, and multiplies the chances of the outcomes it wrote
down: that product is the chance of the whole outcome.
The steps used: units on a line, `layers` layers, in each layer a small turn on both units of every other
neighbouring pair and a link between them. Carried out along a diagonal (`sweep`), a unit is finished soon after
it comes in. Nothing here is new to science.

Readings, fixed before the run:
  W1  it is right: on 14 units with 6 layers, the chance the window machine gives for each outcome it produces
      equals the full list's amplitude squared (200 outcomes, to 1e-10 of the value), with fewer units in play
      than 14.
  W2  it goes far past the list: 1,000 units, 19 layers, never more than 20 units in play. Check at full
      size: the same steps carried out in the opposite direction along the line must give the same chance for
      the same 1,000 outcomes.
  W3  the limit: the units in play are the layers plus one, whatever the number of units, so the list now doubles
      with every LAYER (counted for 9 to 49 layers). In the search every unit is in play to the end, so nothing
      can be scratched; scratching five of its ten units early anyway (measured after round 12) costs most of the
      chance of the right answer.
Run:  python window_run.py > out/window_run.out
"""
import time, numpy as np
from seal_lib import open_state, search_steps
S2 = 2 ** -0.5

def k_h(v, q): w = v.reshape(-1, 2, 1 << q); a = w[:, 0, :].copy(); w[:, 0, :] += w[:, 1, :]; np.subtract(a, w[:, 1, :], out=w[:, 1, :]); v *= S2
def k_ry(v, q, t):
    c, s = np.cos(t / 2), np.sin(t / 2); w = v.reshape(-1, 2, 1 << q); a = w[:, 0, :].copy(); w[:, 0, :] *= c; w[:, 0, :] -= s * w[:, 1, :]; w[:, 1, :] *= c; a *= s; w[:, 1, :] += a
def k_cz(v, a, b):
    if a < b: a, b = b, a
    v.reshape(-1, 2, 1 << (a - b - 1), 2, 1 << b)[:, 1, :, 1, :] *= -1
def units_of(st): return st[1:3] if st[0] == 'cz' else st[1:2] if st[0] in ('h', 'ry') else tuple(st[2]) if st[0] == 'phase' else ()
def in_play(steps, n):
    """The largest number of units in play at once (between a unit's first step and its last), by counting only."""
    first = {}; last = {}
    for i, st in enumerate(steps):
        us = range(n) if st[0] == 'neg' else units_of(st)
        for u in us: first.setdefault(u, i); last[u] = i
    ev = sorted([(first[u], 0) for u in first] + [(last[u], 1) for u in last]); live = best = 0
    for _, kind in ev: live += 1 if kind == 0 else -1; best = max(best, live)
    return best
def window(steps, n, rng=None, forced=None):
    """Carry out the steps holding only the units in play. Outcomes are drawn by chance (rng) or given (forced).
    Returns (outcomes, natural log of the chance of those outcomes, largest number of units in play)."""
    last = {}
    for i, st in enumerate(steps):
        for u in units_of(st): last[u] = i
    psi = np.ones(1); live = []; out = np.zeros(n, dtype=np.int8); logp = 0.0; most = 0
    for i, st in enumerate(steps):
        for u in units_of(st):
            if u not in live: new = np.zeros(2 * len(psi)); new[0::2] = psi; psi = new; live.append(u)          # a unit comes in, at 0
        most = max(most, len(live)); k = len(live); pos = {u: k - 1 - live.index(u) for u in units_of(st)}
        if st[0] == 'h': k_h(psi, pos[st[1]])
        elif st[0] == 'ry': k_ry(psi, pos[st[1]], st[2])
        elif st[0] == 'cz': k_cz(psi, pos[st[1]], pos[st[2]])
        else: raise ValueError(st[0])
        for u in units_of(st):
            if last[u] == i:                                                                                  # finished: measure it, write the outcome down, scratch it
                w = psi.reshape(-1, 2, 1 << (len(live) - 1 - live.index(u))); p1 = float((w[:, 1, :] ** 2).sum()); p1 = min(max(p1, 0.0), 1.0)
                b = int(forced[u]) if forced is not None else int(rng.random() < p1); pb = p1 if b else 1 - p1
                if pb <= 0: return out, -np.inf, most
                psi = w[:, b, :].reshape(-1) / np.sqrt(pb); live.remove(u); out[u] = b; logp += np.log(pb)
    return out, logp, most
def line_steps(n, layers, rng, direction=+1):
    """The steps on a line, ordered along a diagonal so that units finish early. direction -1: the same steps
    carried out from the other end of the line."""
    blocks = [(l, q, float(rng.uniform(0.4, 2.7)), float(rng.uniform(0.4, 2.7))) for l in range(layers) for q in range(l % 2, n - 1, 2)]
    blocks.sort(key=lambda b: (direction * b[1] + b[0], b[0])); return [s for l, q, t1, t2 in blocks for s in (('ry', q, t1), ('ry', q + 1, t2), ('cz', q, q + 1))]

def main():
    print("THE WINDOW MACHINE (experiment 22): hold only the units in play; scratch a unit once it is finished\n")
    print("W1  the check on 14 units, 6 layers, against the full list (16,384 numbers)")
    n, layers = 14, 6; worst = 0.0; most = 0; rng = np.random.default_rng(22)
    for trial in range(4):
        seed = 100 + trial; st = line_steps(n, layers, np.random.default_rng(seed)); psi = open_state(st, n); assert np.abs(psi.imag).max() < 1e-12
        for _ in range(50):
            out, logp, m = window(st, n, rng); x = int(sum(int(b) << u for u, b in enumerate(out))); ref = psi[x].real ** 2; worst = max(worst, abs(np.exp(logp) - ref) / ref); most = max(most, m)
    print(f"    200 outcomes: the window machine's chance against the list's, largest difference {worst:.1e} of the value; most units in play: {most} of {n}")
    ok1 = worst < 1e-10 and most < n; print(f"    W1 {'holds' if ok1 else 'FAILS'}\n")

    n, layers = 1000, 19; seed = 2022
    print(f"W2  {n:,} units, {layers} layers (a full list would be 2^1000 = {2.0 ** 1000:.0e} numbers)")
    st = line_steps(n, layers, np.random.default_rng(seed)); t = time.time(); out, logp, most = window(st, n, rng); dt = time.time() - t
    print(f"    steps: {len(st):,} ({sum(s[0] == 'ry' for s in st):,} small turns, {sum(s[0] == 'cz' for s in st):,} links)")
    print(f"    most units in play: {most};  numbers held at most: {2 ** most:,} ({2 ** most * 8 / 1e6:.0f} MB);  {dt:.0f} seconds")
    print(f"    outcome of all {n:,} units written down: {int(out.sum())} ones, {n - int(out.sum())} zeros; it begins {''.join(map(str, out[:40]))}...")
    print(f"    the chance of exactly this outcome: 10^{logp / np.log(10):.3f}")
    st2 = line_steps(n, layers, np.random.default_rng(seed), direction=-1); assert sorted(map(str, st)) == sorted(map(str, st2)) and st != st2
    t = time.time(); _, logp2, most2 = window(st2, n, forced=out); dt2 = time.time() - t
    print(f"    the same steps from the other end of the line, the same outcome asked for: 10^{logp2 / np.log(10):.3f}   (difference {abs(logp - logp2):.1e} in the natural log; {most2} units in play; {dt2:.0f} seconds)")
    ok2 = abs(logp - logp2) < 1e-6 and most <= 20; print(f"    W2 {'holds' if ok2 else 'FAILS'}\n")

    print("W3  the limit")
    print("    units in play on a line of 1,000 units, by the number of layers (counted, not run; 8 bytes a number):")
    for d in (9, 19, 29, 39, 49):
        m = in_play(line_steps(1000, d, np.random.default_rng(1)), 1000); print(f"      {d:>2} layers: {m:>2} units in play, {2.0 ** m * 8:.1e} bytes")
    n = 10; N = 1 << n; w = 677; R = 25; m = in_play(search_steps(n, w, R), n)
    print(f"    the search on {n} units, {R} rounds: {m} of {n} units in play to the end: nothing can be scratched")
    def rnd(psi): psi[w] = -psi[w]; mu = psi.mean(); psi *= -1; psi += 2 * mu
    psi = np.full(N, N ** -0.5)
    for _ in range(12): rnd(psi)
    idx = np.arange(N); early = 0.0
    for b in range(32):
        part = np.where((idx & 31) == b, psi, 0.0); pb = float(part @ part)
        if pb > 0:
            part /= np.sqrt(pb)
            for _ in range(R - 12): rnd(part)
            early += pb * part[w] ** 2
    full = psi.copy()
    for _ in range(R - 12): rnd(full)
    print(f"    chance of the right answer: {full[w] ** 2:.4f} with every unit kept;  {early:.4f} if five of the ten units are measured and scratched after round 12")
    ok3 = early < 0.5 * full[w] ** 2 and m == n; print(f"    W3 {'holds' if ok3 else 'FAILS'}: scratching works for finished units only\n")
    print("Reading: W1 " + ('holds' if ok1 else 'FAILS') + ", W2 " + ('holds' if ok2 else 'FAILS') + ", W3 " + ('holds' if ok3 else 'FAILS') + ".")
    print("Storing a part and scratching it works when the scratched units are finished. The list then follows the units in play, not the total.")

if __name__ == '__main__': main()
