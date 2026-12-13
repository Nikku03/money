"""Can each neuron carry its own output? (experiment 25: the test physicists use, Bell's)

The person (2026-12-13): "why do we need to store the numbers when the output of that one neurons is gonna be the
output of it, we need to make a way that the instant engtanglement establishes and algorithm is run we don't read
the output, but only after interference can run, so we just get one answer."

Link, run, do not look, let the interference finish, read one answer: that IS how a quantum computer works. The
question here is the one assumption in it that a normal computer has to make good on: that every neuron can carry
its own output, with nothing kept for the group. There is a standard test of exactly that (Bell 1964; in this
form Clauser, Horne, Shimony and Holt 1969, and Greenberger, Horne and Zeilinger / Mermin for three), run in
laboratories many times (Nobel Prize in Physics 2022). Nothing here is new to science.

The pair game: two neurons are prepared together in any way they like and then separated. Each is asked one of
two questions (0 or 1, picked by chance) and answers 0 or 1 without hearing the other's question. They win when
their answers are EQUAL, except when both were asked question 1: then they win when their answers DIFFER.
The three game: three neurons; the questions are 000, 011, 101 or 110. They win when the number of 1s among
their answers is even for 000 and odd for the other three.

Readings, fixed before the run:
  Q1  neurons that each carry their own output win the pair game at most 3 times in 4: every one of the 16 fixed
      rules (an answer for each question, for each neuron), and neurons that each carry their own arrow (any two
      chances of answering 1, in steps of 0.05), reach 0.75 and no more. A note shared beforehand only picks
      among such rules, so it cannot do better than the best of them.
  Q2  a linked pair held as ONE state of four numbers wins about 0.8536 (the known value, cos^2 of 22.5 degrees),
      worked out exactly and played 1,000,000 times by measuring.
  Q3  three neurons: own outputs win at most 0.75 (all 64 rules); three linked neurons win every time.
Run:  python bell_run.py > out/bell_run.out
"""
import itertools, numpy as np
from seal_lib import open_state

def pair_win(x, y, a, b): return (a ^ b) == (x & y)
def three_win(q, ans): return (sum(ans) % 2) == (1 if any(q) else 0)
THREE_Q = [(0, 0, 0), (0, 1, 1), (1, 0, 1), (1, 1, 0)]

def main():
    rng = np.random.default_rng(25)
    print("CAN EACH NEURON CARRY ITS OWN OUTPUT? (experiment 25)\n")
    print("Q1  the pair game with neurons that each carry their own output")
    rules = list(itertools.product((0, 1), repeat=2)); wins = []                       # a rule: (answer to question 0, answer to question 1)
    for f in rules:
        for g in rules: wins.append(np.mean([pair_win(x, y, f[x], g[y]) for x in (0, 1) for y in (0, 1)]))
    print(f"    all 16 fixed rules: best {max(wins):.4f}, worst {min(wins):.4f}; {sum(w == max(wins) for w in wins)} of them reach the best")
    p = np.arange(0, 1.0001, 0.05); A0, A1, B0, B1 = np.meshgrid(p, p, p, p, indexing='ij')
    def same(pa, pb): return pa * pb + (1 - pa) * (1 - pb)
    w = (same(A0, B0) + same(A0, B1) + same(A1, B0) + (1 - same(A1, B1))) / 4; best_arrow = float(w.max())
    print(f"    each neuron its own arrow (its chance of answering 1 set freely for each question; {w.size:,} settings): best {best_arrow:.4f}")
    ok1 = abs(max(wins) - 0.75) < 1e-12 and best_arrow <= 0.75 + 1e-12; print(f"    Q1 {'holds' if ok1 else 'FAILS'}: 3 in 4 is the ceiling\n")

    print("Q2  the pair game with a linked pair held as one state (four numbers for the two neurons together)")
    th = (0.0, np.pi / 2); ph = (np.pi / 4, -np.pi / 4); exact = []; played = 0; won = 0
    for x in (0, 1):
        for y in (0, 1):
            psi = open_state([('h', 0), ('cx', 0, 1), ('ry', 0, th[x]), ('ry', 1, ph[y])], 2); pr = np.abs(psi) ** 2     # arrangement = a + 2 b
            exact.append(sum(pr[a + 2 * b] for a in (0, 1) for b in (0, 1) if pair_win(x, y, a, b)))
            out = rng.choice(4, size=250000, p=pr / pr.sum()); played += len(out); won += int(sum(pair_win(x, y, int(o) & 1, int(o) >> 1) for o in np.unique(out) for _ in range(int((out == o).sum()))))
    print(f"    the state before any question: {', '.join(f'{v.real:+.4f}' for v in open_state([('h', 0), ('cx', 0, 1)], 2))}  (for 00, 01, 10, 11: the two always agree, and neither has a state of its own)")
    print(f"    worked out exactly: {np.mean(exact):.4f} for each pair of questions {[round(float(e), 4) for e in exact]};  known value {np.cos(np.pi / 8) ** 2:.4f}")
    print(f"    played {played:,} times by measuring: won {won / played:.4f}")
    ok2 = abs(np.mean(exact) - np.cos(np.pi / 8) ** 2) < 1e-12 and abs(won / played - np.mean(exact)) < 0.002; print(f"    Q2 {'holds' if ok2 else 'FAILS'}: above the ceiling of 0.75\n")

    print("Q3  the three game")
    wins3 = [np.mean([three_win(q, (f[q[0]], g[q[1]], h[q[2]])) for q in THREE_Q]) for f in rules for g in rules for h in rules]
    print(f"    own outputs, all 64 fixed rules: best {max(wins3):.4f}")
    ex3 = []; played = won = 0
    for q in THREE_Q:
        st = [('h', 0), ('cx', 0, 1), ('cx', 0, 2)] + [s for u in range(3) for s in ((('sdg', u), ('h', u)) if q[u] else (('h', u),))]; pr = np.abs(open_state(st, 3)) ** 2
        ex3.append(sum(pr[k] for k in range(8) if three_win(q, [(k >> u) & 1 for u in range(3)])))
        out = rng.choice(8, size=25000, p=pr / pr.sum()); played += len(out); won += int(sum(three_win(q, [(int(o) >> u) & 1 for u in range(3)]) for o in out))
    print(f"    three linked neurons held as one state (eight numbers): exactly {np.mean(ex3):.4f}; played {played:,} times: won {won:,}")
    ok3 = abs(max(wins3) - 0.75) < 1e-12 and abs(np.mean(ex3) - 1) < 1e-12 and won == played; print(f"    Q3 {'holds' if ok3 else 'FAILS'}\n")
    print("Reading: Q1 " + ('holds' if ok1 else 'FAILS') + ", Q2 " + ('holds' if ok2 else 'FAILS') + ", Q3 " + ('holds' if ok3 else 'FAILS') + ".")
    print("Neurons that each carry their own output cannot behave as linked neurons do. The link is not inside either neuron:")
    print("something has to hold it for the group. In a normal computer that is memory (the numbers); in a quantum computer it is nature.")

if __name__ == '__main__': main()
