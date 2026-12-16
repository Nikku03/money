"""What if the machine is made to make patterns? (experiment 41)

The person (2026-12-16), after experiment 40 (no shape and no formula shrinks the list; a short description needs
a pattern): "what if we make it to make patterns?"

Two known ways to make a machine keep a pattern, both tried here on the thread's kind of algorithm (a line of
units; a step is a turn on every unit, any angle, then a link between every two neighbours):
  CUT    force it: after every step the memory (small tables along the line) is cut back to tables of 8, whatever
         the state needed. The memory stays small for ever; the question is whether what it holds is still the
         machine's state. Judged on 16 units against the full list.
  LOOK   let the machine tidy itself: after every step each unit is looked at (measured) with chance p. A unit
         that has been looked at has a definite value and is tangled with nothing, so tangling is removed as fast
         as the links make it. Run on 100 units for 1,000 steps with tables that are allowed to grow up to 64 and
         are otherwise exact (at each cut only what weighs under 1e-12 is dropped); a run stops when tables of 64 no
         longer hold the state, that is when the cap has cost more than 1e-8 ('the pattern is lost').
Nothing here is new to science: cutting tables is how every table simulator works (experiments 23-35), and that
looking often enough keeps a machine's tangling small for any number of steps is the 'measurement-induced
transition' (Li, Chen and Fisher 2018; Skinner, Ruhman and Nahum 2019). What is also known and NOT tested here: a
machine whose state always has such a pattern can be imitated step for step by an ordinary computer (that is what
the small memory means), so it cannot beat one; the algorithms that are hoped to beat ordinary computers pass
through states with no such pattern and only END in one.
Nothing ran on a quantum computer.

Known before the readings were fixed (practice, seed 900; out/pat_practice.out is kept):
  the tables with looks agree with the full list at 12 units (share 1 to twelve digits; each look's chance to
  3e-7, since at each cut what weighs under 1e-12 is dropped; my first mark of 1e-9 for the chances was wrong for
  that reason and is 1e-5 below). CUT, 16 units, tables of 8: the share of the true state at 2, 4, 8, 12, 20, 40,
  80 steps was 1.0000, 1.0000, 0.9657, 0.9121, 0.6537, 0.3598, 0.0947 (my first guess, under 0.05 by 20 steps,
  was wrong: on a line the loss is slower). LOOK, 100 units, 1,000 steps, first pass: p = 0, 0.05, 0.1 lost the
  pattern at steps 9, 11, 12; p = 0.2 stopped at step 237, but only because the stopping rule counted what is
  dropped as negligible at every cut. The rule was then tied to the cap alone (what the cap costs) and the pass
  run again; the kept output is that second pass: p = 0, 0.05, 0.1 at steps 9, 11, 12; p = 0.2 all 1,000 steps
  with tables up to the cap of 64 (largest memory 189,912 numbers, usual 60,010); p = 0.3 all 1,000 (largest
  17,450, usual 6,290, largest table 30); p = 0.5 all 1,000 (largest 1,768, usual 1,074, largest table 8).

Settings, fixed before the run: seed 41. CUT: 16 units, 3 algorithms, tables cut to 8, the share of the true state
after 2, 4, 8, 12, 20, 40 and 80 steps. LOOK: 100 units, 1,000 steps, p = 0, 0.05, 0.1, 0.2, 0.3 and 0.5, one run
each; at every cut of the tables the smallest tables that lose under 1e-12 are kept, up to 64.

Readings, fixed before the run:
  Q1  the tools are right: the tables along a line, with looks, give the full list's state at 12 units after 30
      steps (share within 1e-9 of 1) and the same chance for every look's result (to 1e-5).
  Q2  a forced pattern goes wrong: with the memory cut to tables of 8 after every step, the share of the true
      state never rises as steps are added, is above 0.99 at 4 steps and under 0.5 at 80.
  Q3  left alone (p = 0), 100 units lose the pattern within 10 steps.
  Q4  looked at enough (p = 0.3 and p = 0.5), 100 units run all 1,000 steps exactly from a memory that never
      passes 100,000 numbers.
  Q5  more looking, more pattern: the steps run before the pattern is lost never fall as p rises, and the usual
      memory at p = 0.5 is under the usual memory at p = 0.3.
Run:  python pat_run.py > out/pat_run.out      (some minutes)
"""
import sys, time, numpy as np

class Line:
    """Small tables along a line of n units (a matrix product state), kept in the standard form with a 'centre'."""
    def __init__(s, n, cap, eps=1e-12): s.n = n; s.cap = cap; s.eps = eps; s.A = [np.ones((1, 2, 1)) * np.array([1.0, 0.0])[None, :, None] for _ in range(n)]; s.lost = 0.0; s.forced = 0.0; s.c = 0
    def numbers(s): return sum(a.size for a in s.A)
    def side(s): return max(a.shape[2] for a in s.A)
    def turns(s, th):
        for i in range(s.n): c, w = np.cos(th[i] / 2), np.sin(th[i] / 2); s.A[i] = np.einsum('xy,lyr->lxr', np.array([[c, -w], [w, c]]), s.A[i])
    def links(s):
        """A link on every pair of neighbours, left to right; each cut of the tables is made at the centre."""
        assert s.c == 0
        for i in range(s.n - 1):
            a, b = s.A[i], s.A[i + 1]; l, r = a.shape[0], b.shape[2]; th = np.einsum('lxm,myr->lxyr', a, b); th[:, 1, 1, :] *= -1
            u, S, vh = np.linalg.svd(th.reshape(l * 2, 2 * r), full_matrices=False); w = S ** 2; tot = w.sum(); tail = tot - np.cumsum(w); m = int(np.argmax(tail <= s.eps * tot)) + 1
            if m > s.cap: m = s.cap; s.forced += float(tail[m - 1] / tot)      # the cap bites: more is lost than was allowed
            s.lost += float(tail[m - 1] / tot); S = S[:m] / np.sqrt(w[:m].sum() / tot); s.A[i] = u[:, :m].reshape(l, 2, m); s.A[i + 1] = (S[:, None] * vh[:m]).reshape(m, 2, r)
        s.c = s.n - 1
    def look(s, p, rng, log=None):
        """Right to left: each unit is looked at with chance p (the centre is on it, so its chances are its own
        table's), then the centre moves on."""
        assert s.c == s.n - 1
        for i in range(s.n - 1, -1, -1):
            a = s.A[i]
            if p > 0 and rng.random() < p:
                p1 = float((a[:, 1, :] ** 2).sum() / (a ** 2).sum()); x = int(rng.random() < p1); a = a.copy(); a[:, 1 - x, :] = 0; a = a / np.sqrt((a ** 2).sum()); s.A[i] = a
                if log is not None: log.append((i, x, p1))
            if i > 0: l, _, r = a.shape; q, rr = np.linalg.qr(a.reshape(l, 2 * r).T); k = q.shape[1]; s.A[i] = q.T.reshape(k, 2, r); s.A[i - 1] = np.einsum('lxm,mk->lxk', s.A[i - 1], rr.T)
        s.c = 0
    def state(s):
        f = s.A[0]
        for t in s.A[1:]: f = np.tensordot(f, t, axes=(-1, 0))
        return f.reshape(-1)                                       # unit 0 is the first (most significant) place

def full_step(psi, n, th, events):
    """The same step on the full list: turns, links between neighbours, then the recorded looks (unit, value)."""
    psi = psi.reshape((2,) * n)
    for i in range(n): c, w = np.cos(th[i] / 2), np.sin(th[i] / 2); a = np.moveaxis(psi, i, 0); a0, a1 = a[0].copy(), a[1].copy(); a[0] = c * a0 - w * a1; a[1] = w * a0 + c * a1
    for i in range(n - 1): sl = [slice(None)] * n; sl[i] = 1; sl[i + 1] = 1; psi[tuple(sl)] *= -1
    chances = []
    for i, x, _ in events: a = np.moveaxis(psi, i, 0); chances.append(float((a[1] ** 2).sum() / (psi ** 2).sum())); a[1 - x] = 0; psi /= np.sqrt((psi ** 2).sum())
    return psi.reshape(-1), chances

def main(practice=False):
    t00 = time.time(); seed = 900 if practice else 41; rng = np.random.default_rng(seed)
    print("WHAT IF THE MACHINE IS MADE TO MAKE PATTERNS? (experiment 41)" + ("   [practice]" if practice else "") + "\n")
    print("Q1  the tools: the tables along a line against the full list, 12 units, 30 steps, each unit looked at with chance 0.2 (tables free to grow)")
    n = 12; m = Line(n, 64); psi = np.zeros(1 << n); psi[0] = 1; worst = 0.0; looks = 0
    for _ in range(30):
        th = rng.uniform(-np.pi, np.pi, n); ev = []; m.turns(th); m.links(); m.look(0.2, rng, ev); psi, ch = full_step(psi, n, th, ev); looks += len(ev)
        worst = max([worst] + [abs(a - b[2]) for a, b in zip(ch, ev)])
    v = m.state(); sh = float((v @ psi) ** 2 / ((v @ v) * (psi @ psi))); ok1 = abs(sh - 1) < 1e-9 and worst < 1e-5
    print(f"    after 30 steps and {looks} looks: share of the full list's state {sh:.12f}; the chance of every look's result within {worst:.1e}   Q1 {'holds' if ok1 else 'FAILS'}\n")

    print("Q2  CUT: force a pattern by cutting the memory back to tables of 8 after every step (16 units; the list is 65,536 numbers)")
    n = 16; marks = (2, 4, 8, 12, 20, 40, 80); cut = {k: [] for k in marks}; mem = []
    for _ in range(3):
        m = Line(n, 8); psi = np.zeros(1 << n); psi[0] = 1
        for k in range(1, max(marks) + 1):
            th = rng.uniform(-np.pi, np.pi, n); m.turns(th); m.links(); m.look(0, rng); psi, _ = full_step(psi, n, th, [])
            if k in marks: v = m.state(); cut[k].append(float((v @ psi) ** 2 / ((v @ v) * (psi @ psi))))
        mem.append(m.numbers())
    print(f"    the memory never passes {max(mem):,} numbers. How much of the machine's true state it still holds (mean of 3 algorithms):")
    print("    steps   " + " ".join(f"{k:>7}" for k in marks)); print("    share   " + " ".join(f"{np.mean(cut[k]):>7.4f}" for k in marks))
    c = {k: float(np.mean(cut[k])) for k in marks}; ok2 = c[4] > 0.99 and c[80] < 0.5 and all(c[a] >= c[b] - 1e-9 for a, b in zip(marks, marks[1:]))
    print(f"    Q2 {'holds' if ok2 else 'FAILS'}\n")

    n = 100; steps = 1000; rows = {}
    print(f"Q3-Q5  LOOK: the machine tidies itself: {n} units, {steps:,} steps, each unit looked at with chance p after every step (the list: 2^100 = {2.0 ** 100:.2e} numbers)")
    print(f"    {'p':>5} | {'steps run exactly':>17} | {'largest memory':>15} {'usual memory':>13} {'largest table':>14} | {'lost in all':>11} | {'units looked at a step':>22} | time")
    for p in (0.0, 0.05, 0.1, 0.2, 0.3, 0.5):
        t0 = time.time(); m = Line(n, 64); mems = []; sides = []; done = 0; nl = 0
        for k in range(steps):
            ev = []; m.turns(rng.uniform(-np.pi, np.pi, n)); m.links()
            if m.forced > 1e-8: break
            mems.append(m.numbers()); sides.append(m.side()); m.look(p, rng, ev); nl += len(ev); done += 1
        rows[p] = (done, max(mems) if mems else 0, float(np.median(mems)) if mems else 0, max(sides) if sides else 0, m.lost)
        print(f"    {p:>5.2f} | {done:>10,} of {steps:,} | {rows[p][1]:>15,} {rows[p][2]:>13,.0f} {rows[p][3]:>14} | {m.lost if done == steps else float('nan'):>11.1e} | {nl / max(done, 1):>22.1f} | {time.time() - t0:.0f} s", flush=True)
    ok3 = rows[0.0][0] < 10; ok4 = all(rows[p][0] == steps and rows[p][1] < 100_000 for p in (0.3, 0.5)); ps = (0.0, 0.05, 0.1, 0.2, 0.3, 0.5)
    ok5 = all(rows[a][0] <= rows[b][0] for a, b in zip(ps, ps[1:])) and rows[0.5][2] < rows[0.3][2]
    print(f"    (a run stops at the step where tables of 64 would no longer hold the state: the pattern is lost)")
    print(f"    Q3 (left alone, the pattern is lost within 10 steps) {'holds' if ok3 else 'FAILS'}   Q4 (looked at enough, all {steps:,} steps from a small memory) {'holds' if ok4 else 'FAILS'}   Q5 (more looking, more pattern) {'holds' if ok5 else 'FAILS'}")
    print("\nReading: " + ", ".join(f"Q{i + 1} {'holds' if ok else 'FAILS'}" for i, ok in enumerate((ok1, ok2, ok3, ok4, ok5))) + f".   [{time.time() - t00:.0f} s]")

if __name__ == '__main__': main(practice=len(sys.argv) > 1 and sys.argv[1] == 'practice')
