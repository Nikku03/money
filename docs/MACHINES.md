# Three machines: the processor, the wave computer and the quantum machine

Asked for on 2026-12-28: "get wave computer and quantum computer model and how it is using all 3 (cpu, wave
computer and quantum computer) to handle our requirements and things we are doing here."

The two models were built on the machine branch `claude/upbeat-johnson-ucoh17` and are copied into
`research/machines/` at its commit `b90cf81`, byte for byte (that branch is never merged into this one).
**Both are simulations on an ordinary processor.** Nothing runs on light and nothing runs on a real quantum
computer, here or there.

## What each machine is

**The processor (CPU).** What everything in this repo already runs on. Exact, cheap, and it holds the measured
numbers it is given.

**The wave computer** (`research/machines/wave_run.py`, experiment 52: declared `861cdab`, run `8941714`,
7 of 7 readings HOLD, 92 seconds). Light in parallel channels, bent by couplers and lenses. One pass multiplies a
vector by a matrix: every output is formed at once. Its own readings: energy kept to 1e-15; a slit's dark lines at
500.0-500.5 against the textbook's 500; a drawn matrix and the mesh built for it agree to 1e-15; a loop that
solves equations converged in 250, 2,508 and 21,884 round trips; three phase plates read 96.7% of unseen
handwritten digits (a straight line scores 97.1%, a small network 98.2%); Grover's search over 1,048,576 channels
in 804 passes. Its two hard limits, also measured there: the twin is **47,444 times slower** than plain
multiplication, and to hold `k` tangled quantum units it needs 2^k channels (50 units about 1,100 m2 of
hardware; 100 units about 2,486 Earths). Couplers off by 0.02 radian drop the likeness of the answer to
0.9939, 0.9873, 0.9743, 0.9506 as the mesh grows.

**The quantum machine** (`research/machines/two_lib.py`, experiment 49). 25 gates and five ways to work out an
answer (the full list, matrix-product tables, the cone of gates that can reach the question, meeting in the
middle, a walk over strings), each answer carrying how far it may be off and whether it is trusted. Its own note:
"a small matrix-product-state and stabilizer simulator of the kind physicists already have (Stim, ITensor,
quimb, Qiskit). **It saves memory, not steps.**"

## How the three were chained (experiment 56)

`research/quantum/three_run.py` on that branch (declared `17a5d18`, run `b90cf81`, 6 of 6 readings HOLD,
4.2 minutes) put the three on one job, fitting two molecules together. Its own division of labour:

- **the CPU** pours the two molecules into a cube of 1.2 A cells, lists the turns, and rounds the answer;
- **the wave computer** scores *every* relative position for one turn in a single pass (a Fourier correlation,
  about a million shifts a pass);
- **the quantum machine** searches the list of 2,628 turns for the best-scoring one (2,628 turns fit in 12 units,
  4,096 rows).

What it measured: the wave pass off the plain answer by 5.1e-16; Grover built from the machine's own gates
(10 units, 8 helpers, 25 rounds, 35,370 gates, 36 seconds) left 99.95% of the weight on the marked row with the
helpers 100% clean; the chain's final pose identical to the plain scan (0.000 A) on both test molecules; the
quantum pick matched the CPU in 20 of 20 tries using a mean of 132 and 129 looks against 2,628. And the price:
one Grover round is about 1,786 elementary gates, so the chain spent **91 times more elementary steps** than the
CPU's own scan, and used the same 5,256 wave passes. A search that can work out its target from a rule, with no
data to load, wins 20 times over (25 looks against 512).

The one number worth carrying: to search 4,096 things the CPU needs 4,096 looks and room for 4,096 numbers, the
wave computer about 50 passes but 4,096 channels of hardware, the quantum machine about 50 looks on 12 units.
That is the real argument for quantum machines - the size of the hardware, not raw speed.

## The same three on a real job of ours

`python3 research/machines/ours_run.py` (recorded in `out/ours_run.out`) runs one job this engine does every
day - who moved with whom, the pond's partners - on 128 of the scan's own stocks at the close of 2026-12-24:

    CPU    : the 128x128 table in 0.4 ms (4,096,000 multiplications).
    WAVE   : one pass scored the first stock against all 128 at once, off the CPU's answer by 1.2e-14
             (256 channels of hardware; the whole table needs 128 such passes).
    QUANTUM: found the most-linked of 8,192 pairs in all 20 tries, a mean 97 looks against the CPU's 8,192
             (13 units hold the 8,192). The pair: AEE and AEP, moving together 0.83.

Both machines get our answer exactly right, which is the point of the check and the end of the good news:

- the wave computer's gain is in hardware we do not have, and its error (1.2e-14) is already below anything a
  price series means;
- the quantum machine's 97 looks against 8,192 is real, but loading those 8,192 measured correlations into it
  costs 8,192 steps of its own. **The saving is in the looking, never in the loading** - and our work is almost
  all loading: measured prices, filings, releases.

## What this repo already recorded about asking machines like these

- The whole market as one 12-qubit state (`research/wholemarket/`, item 26): the simulator agrees with plain
  arithmetic, far slower, so it "adds a view and no information". None of the four questions asked of it on
  2011-2023 passed, so nothing was declared for 2024-2026.
- The quantum pick in `research/strain/`: what was taken from the machine was **its way of asking** - hold the
  week as one linked state and score every combination - not its speed. The search works and is not needed at
  our sizes: an ordinary computer has the exact answer at once.
- A quantum network fitted to stocks traded no better than an ordinary learner.

So the standing rule stands, and these three machines do not change it: **a quantum computer speeds a search; it
does not add information.** Our bottleneck has never been searching - it is that most of what we test has no
edge in it. Say the chain works, say the answers match, and never present any of it as a speed-up or an edge.
