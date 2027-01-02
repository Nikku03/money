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

## The cell on all three, run here (2027-01-02)

Asked for on 2027-01-02: "look at the cell part with 3 components working (cpu, wave and quantum computer
(virtual)) and latest push and run it on the cell like it was intended to."

The cell part is the machine branch's experiment 59: the smallest living cell, *JCVI-syn3A*, in three
dimensions - the published whole-cell model of Thornburg and others (Cell 185:345, 2022) written again in
their own code, on the authors' grid of 8 nm boxes, with the authors' own starting positions, genome and
three-dimensional structures (Zenodo, doi 10.5281/zenodo.5780120; 203 MB, not in git). Four arrangements get
600 seconds of computing each, one core each:

    ALL-HOP  the ordinary computer alone, the authors' way: every molecule hops every 30 millionths of a second.
    FINE     the ordinary computer alone, with the proteins not followed.
    TRIO a/b all three: the processor hops the slow molecules, throws the chance events and runs the chemistry;
             the wave computer carries the 68,000 proteins as one field and gives each new membrane protein its
             spreading cloud; the quantum machine repeats some of those passes with its own gates on 18 units.

`cell_space_run.py` was copied byte for byte from that branch at `c3972c5` and run here unchanged
(`research/machines/out/cell_space_run.out`). **8 of its 9 marks hold, the same 8 as on the machine branch,
and the same numbers where the physics is shared**: the wave computer's field against literal hopping, largest
difference 0.0035 (bar 0.006); its capture cloud 0.0071 and 0.0044 from the hopped count (bar 0.015); the
quantum machine's 18 passes reproducing the wave computer's answers to 6.8e-15 (bar 1e-9); the four-times
longer step leaving the cell's bindings alone; the paper's own averages met for polymerases (64.6 of 187 against
63), ribosomes (177.9 of 503 against 220) and proteins from a message (4.15 against about 4), and missed for a
message's half-life (1.48 minutes against 1.97, the one mark that fails, because our cell has no polysomes).

What differs here is only speed, and it says what the machines cost. This container is faster than the machine
branch's: TRIO reached **55 minutes of cell life** in its 600 seconds (38 there), against 20 minutes for FINE
and 17 seconds for ALL-HOP, and 25 cell-seconds for the authors' own program on a Tesla V100. Of TRIO's 600
seconds the wave computer took 85 (15,848 passes) and the quantum machine 21 (18 passes): **without the other
two the processor would have had 21% more time for the cell**. One quantum pass took 1.14 seconds against the
wave computer's 0.0054 - 212 times as long for the same answer.

## The latest push, run on the contacts (2027-01-02, `research/machines/cell_dock_run.py`)

The newest commit on the machine branch (`c3972c5`, 2026-12-31) is `dock_energy.py`, pushed as a library and
never run there. Its own words: "THE WAVE COMPUTER gives the poses ... THE QUANTUM MACHINE gives the energy",
each contact worked out from the molecules' own integrals with counterpoise, and a three-body term for an
interface that is more than its contacts. It was run here, on six of experiment 55's ten bound complexes with
that experiment's own code and seeds, with the readings TM1-TM8 fixed in the run file's header before the run
(a practice pass first: `out/cell_dock_practice.out`). **6 of 7 marks hold**
(`out/cell_dock_run.out`; about 6,700 seconds, 4,426 of them the machine's).

What the quantum machine can do here, and where it stops:

| the contact | qubits | the machine | chemistry on the same problem | apart | seconds |
|---|---|---|---|---|---|
| polar-polar (two waters), 3.2 A | 24 | -1.581 | -1.583 (exact, same valence space) | 0.002 | 159 |
| oily-polar, 3.6 A | 28 | +0.255 | -0.029 (CCSD(T)) | 0.284 | 258 |
| oily-oily, 2.8 A | 32 | +136.898 | +135.770 (CCSD(T)) | 1.128 | 503 |
| acid-base (a salt bridge), 2.8 A | 42 | -88.5 at the largest tables it could finish | -112.953 (CCSD(T)) | 24.5 (22%) | 550, then stopped |

So TM2 holds (0.010 kcal/mol from the exact answer over five entries, 1.128 from CCSD(T) over ten), and the
machine has a **wall a little above 32 qubits**: an interaction energy is the difference of three large
numbers, each carrying the machine's own error, and the error grows with the size of the pair. The seven
classes past the wall - every pair with a charge in it - were taken from CCSD(T), which needed a second each.
TM4 holds as well: for three waters the three-body term is real but small (chemistry +0.199 on pairs of
-2.712, 7.3%; the machine +0.496, 0.297 from it) - and the machine needed 1,620 seconds against CCSD(T)'s 1.

And the answer to the question experiment 55 left open ("the missing part is not speed but SCORING"): **energy
of this kind is not the missing part.** TM5 holds - the wave computer kept a hit among its hundred places for
6 of 6 complexes, 2,628 turns and about a million shifts a pass, 1.8 minutes a search. But ranking those
hundred places by the table's energy was worse than ranking them by shape overlap for 5 of the 6 (TM6a fails,
1 of 6 against a bar of 4): 1PPE's hit fell from 1st to 79th, 1UDI's from 1st to 78th, 2SNI's from 3rd to
35th. The energy's own favourite pose is usually a buried salt bridge tens of angstroms away (-360 kcal/mol at
45 A for 2PTC), because a table of gas-phase contacts has no water in it and charges no price for burying a
charge. TM6b holds on one case only: barnase with barstar, where shape put the hit 19th and the energy put it
1st at 2.87 A - the one complex of the six whose real interface is a salt-bridge network. Filling the table
out so that no contact of a pose is left out (TM6c, every class pair) helps the ranking but does not turn it
round: 2PTC 7th to 2nd, 1PPE 79th to 43rd, still 1 of 6 as good as shape.

The join back to the cell: in its 600 seconds TRIO a lived 3,319 cell-seconds, in which **2,398 new membrane
proteins were caught by a SecY, 22,242 messages were taken up by ribosomes, 5,439 by degradosomes and 6,273
polymerases read a gene**. Every one of those four contacts is a measured on-rate in the authors' model - how
fast two molecules find each other, not how tightly they hold once met. The wave computer answers the first
question (where a molecule is: checked against literal hopping inside the cell's own run) and the quantum
machine the second (how strongly the chemistry holds: checked against exact chemistry). **Nothing in the
cell's numbers changes, because an on-rate has no interface energy in it.** The chain works, each junction is
checkable, and it is still neither a speed-up nor an edge.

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
