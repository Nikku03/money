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

Eight more files were copied on 2027-01-02, from that branch's head `c3972c5` (the cell on three machines,
and the latest push):

    cell_space_run.py  the smallest living cell (JCVI-syn3A) in three dimensions on all three machines
                       (their experiment 59), 600 seconds of computing for each of four arrangements.
    cell_space.py      the cell on the authors' grid: the shapes, the hopping, the wave computer's field
                       and clouds, the quantum machine's repeat passes.
    cell_life.py, cell_parts.py   the stirred cell underneath it (their experiment 58): genes, chemistry.
    dock_energy.py     THE LATEST PUSH (c3972c5, 2026-12-31, their experiment 65's library, declared
                       nowhere there and never run there): the wave computer gives the docking poses, the
                       quantum machine works out the energy of each contact and of the whole interface.
    mol_lib.py, ground_lib.py   what dock_energy.py imports (the tensor-network solver and its checks).
    bind_run.py        docking by Fourier correlation (their experiment 55), which supplies the poses.
    cell_dock_run.py   OURS, not theirs: the latest push run on the cell's contacts, with the readings
                       fixed in its own header before the run. `out/cell_dock_run.out`.

Check a copy against its origin with
`git show b90cf81:research/quantum/wave_run.py | sha256sum` against `sha256sum wave_run.py`
(`c3972c5` for the eight files of 2027-01-02).

What the runs need that is not in git
 - the cell: the authors' archive (Zenodo, doi 10.5281/zenodo.5780120, 203 MB,
   `Luthey-Schulten-Lab/Minimal_Cell-v1.0.zip`), unpacked; the folder with `CME_ODE/` and `RDME_gCME_ODE/`
   in it is the one argument. Here: `var/cell/unpacked/Luthey-Schulten-Lab-Minimal_Cell-db048ac`.
   Zenodo answered 429 (too many requests) several times before it served the file; retry slowly.
 - the docking: the structure files from the public RCSB site (`https://files.rcsb.org/download/1PPE.pdb`
   and so on), checked against `bind_run.py`'s own checksums. Here: `var/pdb/`.

    python -I cell_space_run.py <the unpacked archive> run        # the cell, 600 s an arrangement
    python -I cell_dock_run.py  <the folder of pdb files> run     # the poses and the energies

Both machines are simulations on an ordinary processor. Nothing here runs on light and nothing runs on a
real quantum computer. `wave_run.py`'s own reading: the twin of the light is 47,444 times slower than plain
multiplication. `two_lib.py`'s own note: "It saves memory, not steps."

`scipy` is needed by `two_lib.py`, and `torch` only by the plate stack in `wave_run.py`; both were installed
on this container on 2026-12-28 (`pip install scipy torch`). `dock_energy.py` also needs `pyscf` for the
molecules' integrals (`pip install scipy pyscf`, 2027-01-02; the machine itself is `mol_lib.py`).
