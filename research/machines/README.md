# The three machines, as this branch holds them

The files beside this one are copies, byte for byte, of the machine branch `claude/upbeat-johnson-ucoh17`
at commit `b90cf81`, taken on 2026-12-28. That branch is never merged into this one (its memory bank differs);
the copies are here so the market engine can run the machines without reaching for git.

    wave_run.py   the wave computer (experiment 52): channels, couplers, free space, a solving loop,
                  a stack of phase plates, and Grover's search done with light.
    two_lib.py    the quantum machine (experiment 49): 25 gates, five ways to answer, each answer
                  carrying how far it may be off and whether it is trusted.
    ask_run.py, one_lib.py, disk_run.py, pat_run.py   what two_lib.py imports.
    ours_run.py   one real job of ours (who moved with whom, in the scan's own stocks) done by all three.

Check a copy against its origin with
`git show b90cf81:research/quantum/wave_run.py | sha256sum` against `sha256sum wave_run.py`.

Both machines are simulations on an ordinary processor. Nothing here runs on light and nothing runs on a
real quantum computer. `wave_run.py`'s own reading: the twin of the light is 47,444 times slower than plain
multiplication. `two_lib.py`'s own note: "It saves memory, not steps."

`scipy` is needed by `two_lib.py`, and `torch` only by the plate stack in `wave_run.py`; both were installed
on this container on 2026-12-28 (`pip install scipy torch`).
