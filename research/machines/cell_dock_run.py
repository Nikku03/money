"""The cell again on the three machines, and the latest push run on the contacts (machines run 2).

The person, 2027-01-02: "look at the cell part with 3 components working (cpu, wave and quantum computer
(virtual)) and latest push and run it on the cell like it was intended to."

What was there to run, and what this is
 - THE CELL PART. research/machines holds byte-for-byte copies of the machine branch
   (claude/upbeat-johnson-ucoh17). Its cell on all three machines is cell_space_run.py (their experiment 59:
   the smallest living cell, JCVI-syn3A, on a grid of 8 nm boxes, from the authors' own starting positions,
   genome and three-dimensional structures). That file is run here unchanged, 600 seconds of computing for
   each of four arrangements, and its own readings S1-S10 stand as it prints them (out/cell_space_run.out).
 - THE LATEST PUSH. The newest commit on that branch (c3972c5, 2026-12-31) adds dock_energy.py and says
   plainly what it is for: "THE WAVE COMPUTER gives the poses ... THE QUANTUM MACHINE gives the energy",
   after the person there asked for exactly that. It was pushed as a library: not declared there, never run.
   This file runs it, on the poses the wave computer finds with experiment 55's own code (bind_run.py,
   unchanged), and joins the answer back to the cell.
 - Nothing in the two machines is changed here. New here: the glue (bind_run's reader keeps no chain, which
   dock_energy.residues wants), the choice of complexes, the readings below, and the join.

The split of work, as the latest push fixes it
 - THE ORDINARY COMPUTER pours the molecules into cells, lists the turns, rounds the answers, and in the
   cell does the hopping, the chance events and the chemistry.
 - THE WAVE COMPUTER scores every relative position of two proteins in one pass (a Fourier correlation,
   about a million shifts a pass, 2,628 turns a complex), and in the cell carries the 68,000 proteins as one
   field and gives each new membrane protein its spreading cloud.
 - THE QUANTUM MACHINE works out the energy: each contact from the molecule's own integrals (a pair of model
   molecules, counterpoise, all valence electrons, the tensor-network solver of their experiments 47-50),
   and the three-body term for an interface that is more than its contacts. In the cell it repeats some of
   the wave computer's passes with its own gates.

Usage: python -I cell_dock_run.py PDBDIR [practice]
  PDBDIR holds the structure files downloaded from the public RCSB site (checked against experiment 55's own
  checksums; not kept in git). CELL_DUMP, if set, is the cell run's raw measurements (written by
  cell_space_run.py with the same variable), read here for the join.

Where the machine is used, and where it is not (decided from the practice numbers below, before this run).
The machine is given every contact whose pair fits in 32 qubits (16 orbitals with all their valence
electrons): polar-polar (24), oily-polar (28), oily-oily (32). The acid-base contact is 42 qubits and is
past the machine's wall here: at the largest tables it could finish in ten minutes it was 22% off the
answer, so that row of the table is taken from CCSD(T) in the same basis and every line that uses it says
so. The wall itself is one of the things this run reports.

Readings, fixed before the run. TM1-TM6 are marks (HOLDS or DOES NOT HOLD); TM7 and TM8 are reported.
TM1  The pieces. Every structure file used matches experiment 55's checksum, and each complex's two sides
     touch (at least 100 pairs of heavy atoms within 4.5 A).
TM2  The quantum machine's energies are right where chemistry can check them. For polar-polar (two waters,
     small enough for the exact answer) the machine's interaction energy is within 0.2 kcal/mol of the exact
     answer in the same valence space at all five distances; every other entry the machine is given is
     within 1.5 kcal/mol of CCSD(T) in the same basis.
TM3  The table is chemistry and not noise: at every distance the acid-base contact (formate with ammonium)
     is the most attractive of all the classes, and its attraction weakens at every step as the two part
     from 2.8 A to 5.0 A. (Reported beside it: the neutral classes are not monotone in this basis. Practice
     showed the water dimer slightly repulsive at 2.8 A and weakly attractive at 5.0 A, which is the minimal
     basis' known failure, not a fault of the machine - the machine matched the exact answer to 0.010 and
     0.001 kcal/mol at those two distances. The first form of this reading asked every class to be monotone;
     practice failed it, so it was narrowed to the charged pair before this run.)
TM4  An interface is not the sum of its contacts. For the trio of three waters: chemistry's three-body term
     (CCSD(T), everything in the trio's own basis) is at least 0.1 kcal/mol in size and at most a fifth of
     the three pairs' sum, and the machine's own three-body term is within 1.5 kcal/mol of it.
TM5  The wave computer's poses, experiment 55 repeated with its own seeds: a hit (the ligand's heavy atoms
     within 5 A, root mean square, of the crystal pose) is among the hundred places kept for at least 5 of
     the 6 complexes.
TM6  Energy against shape, the question experiment 55 left open ("the missing part is not speed but
     SCORING"). Two marks:
     TM6a for at least 4 of the 6 complexes, ranking the hundred kept places by the energy table the library
          was built for (its four classes) puts the first hit at a rank as good as or better than shape
          overlap does;
     TM6b for at least one of the complexes where shape overlap does not rank a hit first, that energy does.
     TM6c (reported) The same two counts with a table that covers every class pair, so that no contact of a
          pose is left out (the six extra pairs are charged or mixed and all past the machine's wall, so
          they come from CCSD(T) in the same basis). Practice showed why this belongs here: of the 25
          residue contacts in a typical 1PPE pose, 4 fell in the library's four classes and 21 outside them.
TM7  (reported) What it cost: seconds an entry for the machine and how many numbers it kept, where its wall
     is, seconds to find one pose's contacts, and seconds for one whole blind search by the wave computer.
TM8  (reported) The join: what the three machines did inside the cell's own run, and what this energy layer
     can and cannot add to it.

Known before the run (practice on this container, 2027-01-02; the cell's own practice is
out/cell_space_practice.out on the machine branch and was repeated here at 45 seconds an arrangement).
 - The machine against chemistry, one contact each, at the ladder 64-128-256 with 4 sweeps:
   polar-polar at 2.8 A, 24 qubits: machine +0.057 against the exact +0.047 (0.010 apart), 181 s;
   at the shorter ladder 64-128 it was +0.111 (0.064 apart), 72 s.
   oily-polar at 3.6 A, 28 qubits: machine +0.255 against CCSD(T) -0.029 (0.284 apart), 289 s.
   oily-oily at 3.6 A, 32 qubits: machine +8.854 against CCSD(T) +7.989 (0.866 apart), 491 s.
   acid-base at 2.8 A, 42 qubits, at chi 64 only: machine -88.5 against CCSD(T) -113.0 (24.5 apart, 22%),
   550 s; the next rung up had not finished after 20 minutes and was stopped. Hence the 32-qubit wall and
   the 1.5 kcal/mol bar: the error grows with the size of the pair, because an interaction energy is the
   difference of three large numbers and each carries the machine's own error.
 - The practice pass of this file (out/cell_dock_practice.out, 2,074 s: one complex, one class from the
   machine at two distances, the acid-base row from chemistry, the trio, the poses): TM1, TM2, TM4, TM5
   held; TM3 failed in its first form and was narrowed (above); TM6a and TM6b failed, 0 of 1. The trio of
   three waters cost the machine 1,725 s for its seven pieces (36 qubits) against 2 s for CCSD(T), and its
   three-body term came out +0.496 against chemistry's +0.199. The poses: 1PPE's hit ranked 1st by shape
   and 10th by the four-class energy, whose own first place was 39.3 A from the crystal pose at -453
   kcal/mol - a buried salt bridge, which this table rewards because it has no water in it and no price for
   burying a charge. So TM6a and TM6b are expected to fail in the run too, and the bars were not moved.
 - The cell part needs no practice here: run unchanged, it gave 8 of its 9 marks, the same 8 as on the
   machine branch, with the same numbers where the physics is shared (S2a 0.0035, S3 6.8e-15).
 - First guess that practice showed wrong: that the machine could do every class in the library's table.
   It cannot do the salt bridge at this size, and that is the interesting part of the cost.

What is NOT claimed, on top of the two libraries' own warnings. Both machines are programs on this
container's processor: nothing ran on light or on a real quantum computer, and neither is faster than the
processor doing the same arithmetic. A minimal basis with counterpoise is too small for dispersion and one
standard orientation is not a contact's own geometry, so the table's numbers are not accurate interaction
energies. The table covers the four classes the library was built for; contacts of any other pair of classes
(acid with acid, base with polar, and so on) are counted and left out of the sum, which is a bias of the
scoring and is reported with every score. The six complexes are enzymes with their inhibitors, docked bound
(both sides cut out of the solved complex), which experiment 55 measured as the easy case. Nothing here is
new to science, and nothing here is a trading signal.
"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '4')
import sys, time, json, hashlib, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bind_run as bd
import dock_energy as de

BASIS, CHI, SWEEPS = 'sto-3g', (64, 128, 256), 4          # the machine's basis, its ladder of table sizes, sweeps at each
PICK = ('2ptc', '1ppe', '2sni', '1udi', '2sic', '1brs')   # six of experiment 55's ten bound complexes, kept with its own index (so its seeds, so its poses)
PICK_P = ('1ppe',)                                        # practice
MACHINE_KINDS = ('polar-polar', 'oily-polar', 'oily-oily')   # up to 32 qubits: the machine's own work
CHEM_KINDS = ('acid-base',)                                  # 42 qubits: past its wall here, so chemistry stands in
EXTRA_KINDS = ('acid-acid', 'acid-oily', 'acid-polar', 'base-base', 'base-oily', 'base-polar')   # the rest of the ten class pairs, for TM6c; all past the wall
TRIO = ('polar', 'polar', 'polar')
TRIO_D = 3.2
HIT = 5.0                                                 # A, root mean square: what counts as finding the crystal pose


def chained(A, chain):
    """bind_run's structure dict in the shape dock_energy.residues wants: its reader keeps no chain letter."""
    return dict(chain=np.array([chain[0]] * len(A['xyz'])), resi=A['seq'], resn=A['res'])


def build_table(say, machine_kinds, chem_kinds, dists, exact_kind='polar-polar'):
    """The contact table: every class at every distance, each from the molecules' own integrals with
    counterpoise. The machine does the classes that fit its wall; chemistry stands in for the rest."""
    tab, rows, cost = {}, [], dict(seconds=0.0, numbers=0, entries=0)
    for kind in tuple(machine_kinds) + tuple(chem_kinds):
        a, b = kind.split('-'); tab[kind] = {}; mine = kind in machine_kinds
        for d in dists:
            t0 = time.time()
            r = de.contact_energy(a, b, d, BASIS, CHI, who=('machine' if mine else 'chem'), sweeps=SWEEPS, exact=(kind == exact_kind))
            dt = time.time() - t0
            ref = 'exact' if 'exact' in r else 'ccsd_t'
            tab[kind][d] = r['machine'] if mine else r.get(ref)
            cost['seconds'] += dt * mine; cost['entries'] += mine
            if mine: cost['numbers'] = max(cost['numbers'], r['cost']['numbers'])
            rows.append(dict(kind=kind, d=d, who='machine' if mine else 'chemistry', machine=r.get('machine'), ref=r.get(ref),
                             which=ref, hf=r.get('hf'), qubits=r['qubits'], seconds=dt,
                             numbers=r['cost']['numbers'] if mine else None))
            if mine:
                say('    %-12s %.1f A  machine %+10.3f   %-7s %+10.3f   difference %+8.3f   (%d qubits, %s numbers, %.0f s)'
                    % (kind, d, r['machine'], ref, r[ref], r['machine'] - r[ref], r['qubits'], '{:,}'.format(r['cost']['numbers']), dt))
            else:
                say('    %-12s %.1f A  chemistry %+8.3f (%s; %d qubits, past the machine\'s wall)   Hartree-Fock %+9.3f   (%.0f s)'
                    % (kind, d, r[ref], ref, r['qubits'], r.get('hf', float('nan')), dt))
    return tab, rows, cost


def score_poses(R, L, chains, kept, truth, table, wide):
    """Every kept place scored three ways: by shape overlap (the wave computer's own score, as it came), by
    the library's four-class table, and by a table that leaves no contact of the pose out."""
    Ra, La = chained(R, chains[0]), chained(L, chains[1]); out = []
    t0 = time.time()
    for rank, ((sc, turn, cell), P) in enumerate(kept, 1):
        con = de.pose_contacts(Ra, La, R['xyz'], P)
        e, used, missing = de.table_energy(con, table)
        ew, usedw, missingw = de.table_energy(con, wide)
        out.append(dict(shape_rank=rank, shape=sc, energy=e, used=used, missing=missing, wide=ew,
                        used_wide=usedw, missing_wide=missingw, rmsd=bd.rmsd(P, truth), contacts=len(con)))
    per = (time.time() - t0) / max(len(kept), 1)
    return out, per


def ranks(scored, key='energy'):
    """Where the first hit sits in each ordering: by shape overlap as kept, and by one of the energy sums."""
    by_shape = sorted(scored, key=lambda r: r['shape_rank'])
    by_energy = sorted(scored, key=lambda r: r[key])
    first = lambda rows: next((i + 1 for i, r in enumerate(rows) if r['rmsd'] <= HIT), None)
    return first(by_shape), first(by_energy), by_energy[0]


def join_report(say):
    """TM8: what the three machines did inside the cell's own run, and what this layer adds to it. The cell
    dump keeps `wave` and `q` as null for the arrangements that use neither machine, which is why each is
    read with a default here (the first printing of this block died on that, and nothing measured changed)."""
    say('\nTM8 The join: the cell\'s own run, and what this layer adds to it (reported)')
    dump = os.environ.get('CELL_DUMP')
    if dump and os.path.exists(dump):
        res = json.load(open(dump)); COLS = None
        try:
            import cell_space as cs; COLS = cs.COLS
        except Exception: pass
        for o in res:
            w = o.get('wave') or [0, 0, 0.0, 0]; q = o.get('q') or [0, 0.0, 0]
            last = o['rows'][-1] if o.get('rows') else None
            g = (lambda nm: float(last[COLS.index(nm)]) if (last is not None and COLS and nm in COLS) else float('nan'))
            say('    %-8s cell time %6.1f s; %s wave passes (%.0f s), %d quantum passes (%.0f s); new membrane proteins caught by a SecY %d; messages taken up by ribosomes %d, by degradosomes %d; polymerases that read a gene %d'
                % (o['label'], o['t'] + o.get('partial', 0), '{:,}'.format(w[0]), w[2], q[0], q[1], len(o.get('capt', [])), g('rib'), g('degb'), g('gene')))
    else:
        say('    (no cell dump given: run cell_space_run.py with CELL_DUMP set, and see out/cell_space_run.out)')
    say('    The cell\'s four contacts - a message on a ribosome, a message on a degradosome, a polymerase on a gene, a new')
    say('    membrane protein on a SecY - are measured on-rates in the authors\' model, set by how fast the two molecules')
    say('    find each other, not by how tightly they hold once met. The wave computer answers the first question (where a')
    say('    molecule is, checked against literal hopping in the cell\'s own S2) and the quantum machine answers the second')
    say('    (how strongly the chemistry holds, checked against exact chemistry in TM2). Nothing in the cell\'s numbers')
    say('    changes: an on-rate has no interface energy in it.')


def main():
    PDB = sys.argv[1].rstrip('/') + '/'; MODE = sys.argv[2] if len(sys.argv) > 2 else 'run'; RUN = MODE == 'run'
    T0 = time.time(); HOLD = {}
    def say(*a): print(*a, flush=True)
    def mark(key, ok): HOLD[key] = bool(ok); return 'HOLDS' if ok else 'DOES NOT HOLD'
    cases = [(k, b) for k, b in enumerate(bd.BOUND) if b[0] in (PICK if RUN else PICK_P)]
    dists = de.DISTANCES if RUN else (2.8, 5.0)
    mine = MACHINE_KINDS if RUN else ('polar-polar',); chem = tuple(CHEM_KINDS) + (tuple(EXTRA_KINDS) if RUN else ())
    kinds = tuple(mine) + tuple(chem)
    four = tuple(k for k in de.PAIRS if k in kinds)          # the four the library's table was built for
    say('The cell again on the three machines, and the latest push on its contacts (machines run 2, %s)' % ('the run' if RUN else 'practice'))
    say('basis %s, the machine\'s ladder %s, %d sweeps at each; %d complexes, %d classes (%d from the machine) x %d distances, one trio'
        % (BASIS, CHI, SWEEPS, len(cases), len(kinds), len(mine), len(dists)))

    # ---------------- TM1 the pieces ----------------
    say('\nTM1 The pieces')
    bad = []
    for k, (pdb, rc, lc, what) in cases:
        f = PDB + pdb + '.pdb'
        if hashlib.sha256(open(f, 'rb').read()).hexdigest() != bd.SHA[pdb]: bad.append(pdb)
    touch = []
    for k, (pdb, rc, lc, what) in cases:
        R = bd.read_pdb(PDB + pdb + '.pdb', rc); L = bd.read_pdb(PDB + pdb + '.pdb', lc); nc, dmin = bd.contacts(R, L); touch.append(nc)
        say('    %s %-44s receptor %5d atoms, ligand %4d; %4d pairs within 4.5 A, closest %.2f A' % (pdb.upper(), what, len(R['xyz']), len(L['xyz']), nc, dmin))
    say('    %d files checked, %d wrong; fewest contacts %d (bar: 100): %s' % (len(cases), len(bad), min(touch), mark('TM1', not bad and min(touch) >= 100)))

    # ---------------- TM2, TM3 the quantum machine's table ----------------
    say('\nTM2 The quantum machine\'s energy of one contact, against chemistry on the same problem (kcal/mol)')
    table, rows, cost = build_table(say, mine, chem, dists)
    ex = [r for r in rows if r['who'] == 'machine' and r['which'] == 'exact']
    cc = [r for r in rows if r['who'] == 'machine' and r['which'] == 'ccsd_t' and r['ref'] is not None]
    worst_ex = max((abs(r['machine'] - r['ref']) for r in ex), default=None)
    worst_cc = max((abs(r['machine'] - r['ref']) for r in cc), default=None)
    say('    largest difference from the exact answer %s (bar 0.2) over %d entries; from CCSD(T) %s (bar 1.5) over %d entries: %s'
        % ('%.3f' % worst_ex if worst_ex is not None else 'none', len(ex), '%.3f' % worst_cc if worst_cc is not None else 'none', len(cc),
           mark('TM2', worst_ex is not None and worst_ex <= 0.2 and (worst_cc is None or worst_cc <= 1.5))))
    say('\nTM3 Is the table chemistry? (every class at every distance, as the scoring will use it)')
    say('    %-12s %s' % ('', '  '.join('%8.1f A' % d for d in dists)))
    for kind in kinds: say('    %-12s %s   %s' % (kind, '  '.join('%10.3f' % table[kind][d] for d in dists), 'the machine' if kind in mine else 'chemistry (past the wall)'))
    best = all(min(table, key=lambda k: table[k][d]) == 'acid-base' for d in dists) if 'acid-base' in table else False
    mono = all(abs(table['acid-base'][dists[i + 1]]) <= abs(table['acid-base'][dists[i]]) + 1e-9 for i in range(len(dists) - 1))
    say('    acid-base the most attractive at every distance: %s; its attraction weakens at every step: %s: %s'
        % ('yes' if best else 'no', 'yes' if mono else 'no', mark('TM3', best and mono)))
    neutral = [k for k in kinds if all(de.MODELS[x][0] == 0 for x in k.split('-'))]
    say('    reported: the neutral classes in this basis - %s' % '; '.join(
        '%s %+.3f at %.1f A to %+.3f at %.1f A' % (k, table[k][dists[0]], dists[0], table[k][dists[-1]], dists[-1]) for k in neutral))

    # ---------------- TM4 the whole interface ----------------
    say('\nTM4 Three together, against the sum of the three pairs (%s at %.1f A, everything in the trio\'s own basis)' % ('-'.join(TRIO), TRIO_D))
    t0 = time.time(); tri_m = de.three_body(TRIO[0], TRIO[1], TRIO[2], TRIO_D, BASIS, CHI, sweeps=SWEEPS, who='machine'); tri_m['wall'] = time.time() - t0
    t0 = time.time(); tri_c = de.three_body(TRIO[0], TRIO[1], TRIO[2], TRIO_D, BASIS, CHI, sweeps=SWEEPS, who='chem'); tri_c['wall'] = time.time() - t0
    for nm, r in (('the machine', tri_m), ('chemistry', tri_c)):
        say('    %-12s whole %+10.3f   three pairs %+10.3f   three-body %+8.3f  (%.1f%% of the pairs; %.0f s for its seven pieces)'
            % (nm, r['whole'], r['pairs'], r['three_body'], 100 * abs(r['three_body']) / max(abs(r['pairs']), 1e-9), r['wall']))
    gap = abs(tri_m['three_body'] - tri_c['three_body'])
    ok4 = abs(tri_c['three_body']) >= 0.1 and abs(tri_c['three_body']) <= 0.2 * abs(tri_c['pairs']) and gap <= 1.5
    say('    bars: chemistry\'s three-body at least 0.1 kcal/mol and at most a fifth of the pairs, the machine within 1.5 of it (%.3f apart): %s'
        % (gap, mark('TM4', ok4)))

    # ---------------- TM5, TM6 the poses and their scoring ----------------
    say('\nTM5 The wave computer\'s poses (experiment 55\'s code and seeds: the ligand handed over turned at random,')
    say('    2,628 turns, a hundred places kept 5 A apart, the ten best rounded), then scored by the machine\'s table')
    wide = {k: table[k] for k in kinds}                      # every class pair: no contact of a pose left out
    narrow = {k: table[k] for k in four}                     # the four the library's table was built for
    rots = bd.rotations(bd.TURN_STEP); found = 0; better = 0; rescued = 0; chances = 0; better_w = 0; rescued_w = 0
    lines = []; search_s = []; per_pose = []
    for k, (pdb, rc, lc, what) in cases:
        R = bd.read_pdb(PDB + pdb + '.pdb', rc); L = bd.read_pdb(PDB + pdb + '.pdb', lc); truth = L['xyz'].copy()
        rng = np.random.default_rng(55 + k); S = bd.draw_turn(rng)      # experiment 55's own seed: 55 + the complex's index in its BOUND list
        c = truth.mean(0); M = dict(L); M['xyz'] = (S @ (truth - c).T).T + c
        n, lo = bd.box_for(R, M, bd.STEP); t0 = time.time()
        out = bd.dock(R, M, rots, n, lo); kept = bd.cluster(out, M, rots, n); dt = time.time() - t0; search_s.append(dt)
        scored, per = score_poses(R, M, (rc, lc), kept, truth, narrow, wide); per_pose.append(per)
        rs, re, bestrow = ranks(scored, 'energy'); _, rw, bestw = ranks(scored, 'wide')
        found += rs is not None; chances += 1
        if rs is not None and re is not None and re <= rs: better += 1
        if rs is not None and rs > 1 and re == 1: rescued += 1
        if rs is not None and rw is not None and rw <= rs: better_w += 1
        if rs is not None and rs > 1 and rw == 1: rescued_w += 1
        miss = np.mean([r['missing'] for r in scored]); use = np.mean([r['used'] for r in scored]); allc = np.mean([r['contacts'] for r in scored])
        say('    %s %-40s box %3d, %3d places kept; hit by shape at rank %-4s by the four-class energy at rank %-4s by the full table at rank %-4s'
            % (pdb.upper(), what, n, len(kept), str(rs or '-'), str(re or '-'), str(rw or '-')))
        say('    %s the four-class energy\'s own first place is %6.2f A from the crystal pose at %+10.1f kcal/mol; the full table\'s is %6.2f A at %+10.1f; a pose has %.0f contacts, %.0f of them in the four classes; search %.1f min, scoring %.2f s a pose'
            % (' ' * 5, bestrow['rmsd'], bestrow['energy'], bestw['rmsd'], bestw['wide'], allc, use, dt / 60, per))
        lines.append(dict(pdb=pdb, shape=rs, energy=re, wide=rw, n=n, kept=len(kept), best_rmsd=bestrow['rmsd'],
                          used=use, missing=miss, contacts=allc, seconds=dt))
    need5 = 5 if RUN else 1
    say('    a hit among the hundred for %d of %d (bar: %d): %s' % (found, chances, need5, mark('TM5', found >= need5)))
    need6 = 4 if RUN else 1
    say('\nTM6 Energy against shape')
    say('    the four-class energy ranked the first hit as well as or better than shape for %d of %d (bar: %d): %s' % (better, chances, need6, mark('TM6a', better >= need6)))
    hard = [l for l in lines if l['shape'] is not None and l['shape'] > 1]
    say('    of the %d complexes where shape does not put a hit first, that energy does for %d (bar: 1): %s' % (len(hard), rescued, mark('TM6b', rescued >= 1)))
    say('    TM6c reported, with every class pair in the table (nothing of a pose left out): as well as or better than shape for %d of %d; first where shape was not for %d of %d'
        % (better_w, chances, rescued_w, len(hard)))

    # ---------------- TM7 the cost ----------------
    say('\nTM7 What it cost (reported)')
    say('    the machine: %d entries, %.0f s in all, %.0f s an entry, at most %s numbers kept, %d qubits at the widest'
        % (cost['entries'], cost['seconds'], cost['seconds'] / max(cost['entries'], 1), '{:,}'.format(cost['numbers']),
           max(r['qubits'] for r in rows if r['who'] == 'machine')))
    say('    its wall: the entries it was not given are %s (%d qubits and up); in practice it was 22%% off CCSD(T) on the salt bridge at the largest tables it could finish in ten minutes, so chemistry stands in for those rows'
        % (', '.join(chem), min(r['qubits'] for r in rows if r['who'] == 'chemistry')))
    say('    the trio of three waters: %.0f s for the machine\'s seven pieces, %.0f s for CCSD(T)\'s' % (tri_m['wall'], tri_c['wall']))
    say('    the wave computer: one blind search %.1f min (2,628 passes, about a million shifts a pass)' % (np.mean(search_s) / 60))
    say('    the ordinary computer: %.2f s to find one pose\'s contacts, %d poses a complex' % (float(np.mean(per_pose)), int(np.mean([l['kept'] for l in lines]))))

    # ---------------- TM8 the join ----------------
    join_report(say)

    say('\nMarks: %d of %d hold (%s)' % (sum(HOLD.values()), len(HOLD), ', '.join('%s %s' % (k, 'yes' if v else 'no') for k, v in HOLD.items())))
    say('time in all %.0f s' % (time.time() - T0))


if __name__ == '__main__': main()
