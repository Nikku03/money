"""The smallest cell with its insides in place: the parts of experiment 59 (the run is cell_space_run.py).

The authors of the whole-cell model of JCVI-syn3A (Thornburg and others, Cell 185:345, 2022, doi
10.1016/j.cell.2021.12.025; files at Zenodo, doi 10.5281/zenodo.5780120) published, beside the stirred model
of experiment 58, a three-dimensional one: the cell as a ball on a grid of 64 x 64 x 64 boxes of 8 nm, the
ribosomes where an electron tomogram found them, the chromosome as a string of beads, and every molecule
hopping from box to box every 30 millionths of a second (their folder RDME_gCME_ODE, run on a graphics card
with their own simulator, Lattice Microbes). This file writes that model again in our own code, on top of the
stirred cell of cell_life.py, which is not changed.

How the authors' files are used. Read as data: the ribosomes' places, the chromosome's path and which of its
46,188 beads lie in which box (model_data/s1c15), and through cell_life.py the stirred model's tables. Their
3D programs were read by us as text and never run or imported; the rules below are written from that reading.
 - The shapes: a ball of 25 boxes' radius; one layer of boxes round it is the shell, the next the membrane; a
   ribosome is its box and the six beside it; 120 degradosomes and 66 SecY sit in shell boxes drawn by chance.
 - A polymerase (187 of them, drifting at 0.22 um2/s, kept out of the ribosomes' boxes) binds a free gene when
   it is in the box of the gene's first letter (their RNAP_on: 4 x 1e-15 x N_A / 11400 / 60 per M per second,
   times the gene's own factor); the gene is then read at a speed set by its letters and the letter pools
   (their TranscriptRateCME); the message appears in the box of the gene's last letter and the polymerase is
   free again there. A polymerase lets go of a gene unread once in 1,000 seconds.
 - A message (drifting at 0.03 to 0.1 um2/s by its length, their Stokes-Einstein formula) binds a free
   ribosome when in the ribosome's own box (40 x 1e-15 x N_A / 60 / 6800 per M per second) and comes off
   with one protein after a time set by its length (12 amino acids a second, a fixed level of loaded
   transfer RNA, as theirs); or it binds a free degradosome in the shell (11 x 1e-15 x N_A / 60 / 2400) and
   is taken apart at 88 letters a second.
 - A new membrane protein drifts (1 um2/s) until it meets a free SecY (1e6 per M per second), which takes
   50 amino acids a second to put it into the membrane.
 - A rate "per M per second" between two molecules becomes a rate between two molecules in the same box by
   dividing by the box's volume times Avogadro's number (308.3); a hop is tried in each of the three
   directions in turn, with chance D x step / (8 nm)2 each way, and a hop into a forbidden box is not made.
 - Once a second the gene events hand their bills to the chemistry, which then runs for that second
   (cell_life.py's 175 reactions) and gives back the pools; the chemistry's volume follows the membrane as
   in their program, while the grid keeps its shape. No DNA is copied (the published 3D model has no copying).
 - The start, as theirs: no polymerase on a gene, no message on a ribosome; messages by chance from the
   table of mean counts, anywhere inside; four fifths of the proteins inside, a fifth in the shell.

Differences that are ours.
 - No polysomes: the authors let ribosomes that sit close together work on one long message; here a message
   is on one ribosome at a time.
 - A gene's first and last letter are put on the bead that lies the same share of the way round the
   chromosome (the authors map genes to beads one by one, 11.9 letters a bead).
 - A box may hold any number of molecules (theirs at most 16). A gene is finished at its own moment, not at
   the end of the second. The two ribosomal operons are one gene each, and no new ribosome is built.
   Proteins already in the membrane are counted, not placed. The loading of transfer RNAs is followed as
   rate equations (cell_life.py).

Three ways to move the molecules (mode).
 allhop  every drifting molecule hops every 30 millionths of a second: the authors' way.
 fine    the proteins are not followed at all (they are taken as evenly spread, and a new membrane protein
         meets a SecY at the evenly-stirred rate); polymerases and messages hop at the authors' step.
 trio    three machines. The ordinary computer hops the polymerases and messages at four times the step (120
         millionths of a second: as long as a polymerase's speed allows on this grid), throws the chance
         events and runs the chemistry. The wave computer (class Wave: a lens, a mask, a lens, as in
         experiment 52's virtual wave computer) carries the proteins as one field of numbers: one pass moves
         the whole field by any number of hop steps at once. It makes one pass a second for all the proteins,
         and for every new membrane protein five short passes that give its spreading cloud at 0.5 to 50
         thousandths of a second, from which the moment and the SecY of its capture are drawn. The cell's
         wall is two patterned plates, one before and one after the pass, shaped once for each pass length by
         a loop (so that nothing leaks through the wall and an even spread stays even); that is not the same
         as a wall that sends each hop back, and how close it comes is one of the run's readings. The quantum
         machine (class QLens: two_lib's gates on a list of 262,144 numbers, 18 units) repeats some of the
         wave computer's passes as a quantum Fourier transform, a mask on the list, and the transform back.
All three machines are programs on one ordinary processor core: the wave computer is that core doing Fourier
transforms, the quantum machine is that core keeping a list. Nothing here ran on light or on a real quantum
computer, and neither twin adds speed. Everything is a simulation; nothing here is new to science.
"""
import math, time, heapq, numpy as np, scipy.fft as sfft, scipy.ndimage as ndi
from scipy.integrate import odeint
import cell_life as life
from cell_life import AREA, F0
from cell_parts import NA

N = 64; N3 = N ** 3; MID = N // 2; LAT = 8e-9; TAU = 30e-6; RAD = 25          # the authors' grid: 64 cubed boxes of 8 nm, steps of 30 millionths of a second
PER = 1.0 / (NA * 1000 * LAT ** 3)                    # a rate constant in 1/M/s as a rate between two molecules in one box, 1/s
EC = 1e-15 * NA
K_RIBO = 40 * EC / 60 / 6800 * PER                    # message + free ribosome in one box (the authors' Ribo_on)
K_DEG = 11 * EC / 60 / 2400 * PER                     # message + free degradosome (their RNAdeg)
K_SECY = 1.0e6 * PER                                  # new membrane protein + free SecY (their secY_on)
K_RNAP = 4 * EC / 11400 / 60 * PER                    # polymerase + gene, times the gene's own factor (their RNAP_on)
R_OFF = 1e-3                                          # a polymerase lets go of a gene (their RNAP_off)
D_PTN, D_RNAP = 1e-12, 0.22e-12                       # m2 a second
STR = [np.int32(N * N), np.int32(N), np.int32(1)]     # a box's number is x*N*N + y*N + z
BEADS = 46188; GENOME = 543379
KNOTS = (16, 66, 166, 500, 1666)                      # steps of 30 us at which a new membrane protein's cloud is read (0.5 to 50 ms)
MARKS = (1, 34, 100, 334, 1000, 3334)                 # steps of 30 us at which the proteins' share in the shell is read in the first tenth of a second
MSUB = dict(allhop=1, fine=1, trio=4)                 # the slow particles' step, in the authors' steps

def d_rna(n):
    """The authors' formula for how fast a message of n letters drifts (Stokes and Einstein)."""
    R = (3 * 337 * n / (4 * math.pi * 6.023e23 * 1.75e6)) ** (1 / 3); return 1.380e-23 * 310 / (6 * math.pi * 1.17 * R)

class Space:
    """The inside of the cell as the authors' files give it: a ball of 25 boxes' radius, a shell, the membrane,
    503 ribosomes where the tomogram found them, the chromosome's path, and degradosomes and SecY placed by chance."""
    def __init__(s, B3, rng, rep=1):
        D = B3 + 'model_data/s1c15/'; C = 's1c15_base_CG_reps00001_00090/s1c15_base/CG/s1c15_base_rep%05d_' % rep
        g = np.indices((N, N, N)) - MID; cyt = (g ** 2).sum(0) <= RAD ** 2; se = np.ones((3, 3, 3), bool)
        d1 = ndi.binary_dilation(cyt, se); shell = d1 & ~cyt; mem = ndi.binary_dilation(d1, se) & ~d1
        rb = np.loadtxt(D + 's1c15_coords_nm_adaptive_fitting_s1c15_trans_id_8nm.txt', delimiter=',', dtype=int)[:, 1:4] + MID
        cg = np.loadtxt(D + C + 'CG_coords.dat', delimiter=',', dtype=int) + MID; fg = np.loadtxt(D + C + 'FG_nodes.dat', delimiter=',', dtype=int)
        flat = lambda a: a[:, 0] * N * N + a[:, 1] * N + a[:, 2]
        kind = np.zeros((N, N, N), np.int8); kind[cyt] = 2; kind[shell] = 3                 # 0 outside, 1 membrane, 2 inside, 3 shell, 4 ribosome, 5 DNA
        arms = np.concatenate([rb] + [rb + np.array(v) for v in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))])
        kind[arms[:, 0], arms[:, 1], arms[:, 2]] = 4; kind[mem] = 1; kind[cg[:, 0], cg[:, 1], cg[:, 2]] = 5
        s.kind = kind.reshape(-1); s.ribo_site = flat(rb).astype(np.int32); s.dna_site = flat(cg).astype(np.int32)
        s.bead_site = np.zeros(BEADS + 1, np.int32)
        for i in range(len(fg)): s.bead_site[fg[i][fg[i] > 0]] = s.dna_site[i]
        taken = set(flat(arms).tolist()) | set(s.dna_site.tolist()); free = np.array([x for x in np.flatnonzero(shell.reshape(-1)) if x not in taken])
        pick = rng.choice(free, 186, replace=False).astype(np.int32); s.deg_site = pick[:120]; s.secy_site = pick[120:]
        s.ok_ptn = np.isin(s.kind, (2, 3, 4, 5)); s.allow = np.concatenate([np.isin(s.kind, (2, 3, 5)), s.ok_ptn])    # where a polymerase may be, then where a message may be
        s.n_rnap = int(s.allow[:N3].sum()); s.n_rna = int(s.ok_ptn.sum()); s.inside = np.flatnonzero(s.kind == 2); s.shell = np.flatnonzero(s.kind == 3)
    def site_of(s, bp): return int(s.bead_site[min(BEADS, 1 + int(bp * BEADS / GENOME))])

class Wave:
    """The wave computer's part: a field of numbers, one for each box, sent through a lens, a mask and a lens (two
    Fourier transforms and a multiplication). One pass moves the whole field forward by any number of hop steps.
    A patterned plate before and after the pass stands for the cell's wall: it is found once for each pass length
    by a loop, so that nothing is lost through the wall and an even spread stays even."""
    def __init__(s, ok):
        th = 2 * np.pi * sfft.fftfreq(N); c = 1 - np.cos(th); s.cx, s.cy, s.cz, s.czh = c[:, None, None], c[None, :, None], c[None, None, :], c[None, None, :N // 2 + 1]
        s.chi = ok.reshape(N, N, N).astype(float); s.passes = 0; s.walls = {}; s.seconds = 0.0; s.loops = 0
    def mask(s, q, n, full=False):
        return ((1 - 2 * q * s.cx) * (1 - 2 * q * s.cy) * (1 - 2 * q * (s.cz if full else s.czh))) ** n        # n hop steps at once
    def lens(s, u, S): s.passes += 1; return sfft.irfftn(sfft.rfftn(u) * S, s=(N, N, N))
    def wall(s, q, n):
        if (q, n) not in s.walls:
            S = s.mask(q, n); a = s.chi.copy()
            for it in range(2000):
                b = s.lens(s.chi * a, S); new = np.where(s.chi > 0, np.sqrt(a / np.maximum(b, 1e-300)), 0.0); s.loops += 1
                done = np.abs(new - a).max() < 1e-10; a = new
                if done: break
            s.walls[(q, n)] = (S, a)
        return s.walls[(q, n)]
    def go(s, u, q, n):
        """The field u after n hop steps of chance q a direction, inside the wall."""
        t0 = time.time(); S, a = s.wall(q, n); out = (s.chi * a * s.lens(a * u.reshape(N, N, N), S)).reshape(-1); s.seconds += time.time() - t0; return out

class QLens:
    """The quantum machine's part: the same lens as a quantum Fourier transform on 18 units (6 for each direction),
    written with the machine's own gates and run on its list of 262,144 numbers. The field is put in as the list
    and read back whole (a real machine could do neither cheaply), and the mask, which shrinks numbers and so is
    not a gate, is applied straight to the list."""
    def __init__(s):
        from two_lib import One, list_run
        s.run = list_run; a = One(18); b = One(18)
        for ax in range(3): a.qft(list(range(6 * ax, 6 * ax + 6))); b.iqft(list(range(6 * ax, 6 * ax + 6)))
        s.G, s.Gi = list(a.G), list(b.G); s.passes = 0; s.seconds = 0.0; s.gates = len(s.G) + len(s.Gi)
    def lens(s, u, Sfull):
        t0 = time.time(); nrm = np.linalg.norm(u); psi = (u / nrm).astype(complex).reshape(-1)
        f = s.run(18, s.G, psi) * Sfull.reshape(-1); out = s.run(18, s.Gi, f).real.reshape(N, N, N) * nrm
        s.passes += 1; s.seconds += time.time() - t0; return out

class Cell3D(life.Cell):
    """One cell with its insides in place. mode 'allhop': every molecule hops every 30 millionths of a second (the
    authors' way). 'fine': the proteins are not followed; polymerases and messages hop at the authors' step.
    'trio': the ordinary computer hops polymerases and messages at four times the step, the wave computer carries
    the proteins as a field, and the quantum machine repeats some of the wave computer's passes."""
    def __init__(s, P, seed, B3, mode='trio', rep=1, deadline=None):
        super().__init__(P, seed); s.mode = mode; sp = s.sp = Space(B3, s.rng, rep); rng = s.rng; nG = s.nG; s.ngene = nG + len(s.R)
        s.mtau = TAU * MSUB[mode]; s.clock = 0.0; s.heap = []; s.deadline = deadline; s.partial = 0.0; s.wall0 = time.time()
        # ---- genes on the chromosome: where a polymerase binds (the gene's first letter) and where it lets go (its last)
        ft = {f['tag']: f for f in s.feats if f['tag']}; se = []
        for g in s.G: f = ft[g['tag']]; se.append((f['end'] - 1, f['start']) if f['minus'] else (f['start'], f['end'] - 1))
        for i, r in enumerate(s.R):
            if r['product']: f = ft[r['tag']]; se.append((f['end'] - 1, f['start']) if f['minus'] else (f['start'], f['end'] - 1))
            else: tags = P['rrna'][i - len(s.trna)]; se.append((max(ft[t]['end'] for t in tags) - 1, min(ft[t]['start'] for t in tags)))
        s.g_start = np.array([sp.site_of(a) for a, b in se], np.int32); s.g_end = np.array([sp.site_of(b) for a, b in se], np.int32)
        isribo = np.array([g['ribo'] for g in s.G]); n0 = s.n0
        fac = np.concatenate([np.where(isribo, 500 / 765, np.where(n0 > 765, 1.0, np.clip(n0, 45, 765) / 765)), [180 / 765 if r['product'] else 1.0 for r in s.R]])
        s.g_k = K_RNAP * fac; s.g_p = 1 - np.exp(-s.g_k * s.mtau)
        s.g_kcat = np.concatenate([np.where(isribo, 20 * 500 / 180, np.clip(20 * n0 / 180, 10, 85)), [20.0 if r['product'] else 85.0 for r in s.R]])
        s.g_base = np.concatenate([s.base, s.rbase]).astype(float); s.g_len = np.concatenate([s.len_nt, s.rlen]); fixed = dict(A=4.0, U=3.0, C=1.0, G=2.0)
        s.g_first = np.array([0.1 ** 2 / (fixed[a] * fixed[b]) for a, b in list(s.first2) + list(s.rfirst2)])
        r = 0.001 / (200 * F0); s.k_tl3 = 12.0 / (r ** 2 + r * s.aac.sum(1) + s.len_aa - 1); s.k_deg3 = 88.0 / s.len_nt; s.k_loc3 = 50.0 / s.len_aa
        s.g_busy = np.full(s.ngene, -1); s.g_token = np.zeros(s.ngene, int); s.genes_at = {}
        for g in range(s.ngene): s.genes_at.setdefault(int(s.g_start[g]), []).append(g)
        # ---- the fixed machines: ribosomes, degradosomes, SecY
        s.ribo_at = np.full(N3, -1, np.int16); s.ribo_at[sp.ribo_site] = np.arange(503); s.ribo_busy = np.full(503, -1)
        s.deg_at = np.full(N3, -1, np.int16); s.deg_at[sp.deg_site] = np.arange(120); s.deg_busy = np.full(120, -1)
        s.secy_at = np.full(N3, -1, np.int16); s.secy_at[sp.secy_site] = np.arange(66); s.secy_busy = np.full(66, -1)
        s.p_ribo = 1 - math.exp(-K_RIBO * s.mtau); s.p_deg = 1 - math.exp(-K_DEG * s.mtau); s.p_secy = 1 - math.exp(-K_SECY * TAU)
        s.psite = np.zeros(2 * N3); s.psite[N3 + sp.ribo_site] = s.p_ribo; s.psite[N3 + sp.deg_site] = s.p_deg
        for site in s.genes_at: s.gene_site_p(site)
        # ---- the moving ones: 187 polymerases, and every message as its own particle
        s.rp_site = rng.choice(sp.inside, 187).astype(np.int32); s.rp_gene = np.full(187, -1)
        cap = 4096; s.m_site = np.zeros(cap, np.int32); s.m_gene = np.zeros(cap, int); s.m_state = np.full(cap, 3, np.int8); s.m_born = np.zeros(cap); s.m_reads = np.zeros(cap, int); s.nm = 0
        for g in range(nG):
            for _ in range(int(s.mrna[g])): s.new_message(g, int(rng.choice(sp.inside)), -1.0)
        s.messages0 = s.nm; s.q_rnap = D_RNAP * s.mtau / LAT ** 2; s.q_rna = np.array([d_rna(n) for n in s.len_nt]) * s.mtau / LAT ** 2; s.q_ptn = D_PTN * TAU / LAT ** 2
        # ---- counters
        s.n = dict(made=0, broken=0, proteins=0, inserted=0, rib=0, deg=0, gene=0, off=0, rrna=0, trna=0); s.exp = dict(rib=0.0, deg=0.0, gene=0.0); s.acc_t = 0.0; s.msec = 0.0
        s.lives = []; s.reads = []; s.rows = []; s.capt = []; s.share = []; s.qdiff = 0.0; s.qdone = -1; s.uneven = 0.0; s.wave = s.q = None
        cyto = np.array([not g['membrane'] for g in s.G]); tot = int(s.n0[cyto].sum()); inner = int(0.8 * tot); s.nptn0 = tot
        if mode == 'trio':
            s.wave = Wave(sp.ok_ptn); s.q = QLens(); s.field = np.zeros(N3); s.field[sp.inside] = inner / len(sp.inside); s.field[sp.shell] = (tot - inner) / len(sp.shell)
            for n in MARKS:                           # the first tenth of a second of the proteins' spreading, by the wave computer, each pass repeated by the quantum machine
                u = s.wave.go(s.field, s.q_ptn, n); s.share.append((round(n * TAU * 1000, 2), float(u[sp.shell].sum() / u.sum()))); s.qcheck(s.field, n, u)
        if mode == 'allhop':
            s.pp = np.concatenate([rng.choice(sp.inside, inner), rng.choice(sp.shell, tot - inner), np.zeros(4096, int)]).astype(np.int32); s.npp = tot
            s.pre_site = np.zeros(0, np.int32); s.pre_gene = []; s.secy_p = np.zeros(N3); s.secy_p[sp.secy_site] = s.p_secy
        s.rebuild()
        if mode == 'trio': s.cloud_check(seed)
    def cloud_check(s, seed, ribos=20, walkers=1000):
        """The wave computer's cloud of a new membrane protein against literal hopping: from 20 ribosomes, the share
        caught by a SecY within 50 thousandths of a second, read off the cloud and counted on 20,000 hopped walkers."""
        rng = np.random.default_rng(seed + 7); sites = s.sp.ribo_site[rng.choice(503, ribos, replace=False)]; pred = []; q = s.q_ptn; ok = s.sp.ok_ptn
        for site in sites:
            u = np.zeros(N3); u[site] = 1.0; H = 0.0; tp = 0.0; hp = 0.0
            for n in KNOTS: h = K_SECY * float(np.maximum(s.wave.go(u, q, n)[s.sp.secy_site], 0.0).sum()); H += 0.5 * (h + hp) * (n * TAU - tp); tp = n * TAU; hp = h
            pred.append(1 - math.exp(-H))
        P = np.repeat(sites, walkers).astype(np.int32); pcap = np.zeros(N3, np.float32); pcap[s.sp.secy_site] = s.p_secy; total = len(P)
        for k in range(KNOTS[-1]):
            r = rng.random((4, len(P)), dtype=np.float32)
            for ax in range(3):
                ra = r[ax]; new = P + ((ra < q).astype(np.int32) - (ra > 1 - q)) * STR[ax]; P = np.where(ok[new], new, P)
            P = P[r[3] >= pcap[P]]
        s.cloud = (float(np.mean(pred)), 1 - len(P) / total, total)
    def qcheck(s, u, n, w):
        """The quantum machine does one of the wave computer's passes with its own gates; the two answers are compared."""
        S, a = s.wave.wall(s.q_ptn, n); alt = (s.wave.chi * a * s.q.lens(a * u.reshape(N, N, N), s.wave.mask(s.q_ptn, n, full=True))).reshape(-1)
        s.qdiff = max(s.qdiff, float(np.abs(alt - w).max() / np.abs(w).max()))
    # ---- bookkeeping of who is free
    def gene_site_p(s, site):
        fr = [s.g_p[g] for g in s.genes_at[site] if s.g_busy[g] < 0]; s.psite[site] = max(fr) if fr else 0.0
    def new_message(s, g, site, born):
        if s.nm == len(s.m_site):
            for k in ('m_site', 'm_gene', 'm_state', 'm_born', 'm_reads'): a = getattr(s, k); setattr(s, k, np.concatenate([a, np.full(len(a), 3, a.dtype)]))
        i = s.nm; s.nm += 1; s.m_site[i] = site; s.m_gene[i] = g; s.m_state[i] = 0; s.m_born[i] = born; s.m_reads[i] = 0
    def sync(s): k = s.mK; s.rp_site[s.mId[:k]] = s.mP[:k]; s.m_site[s.mId[k:]] = s.mP[k:]
    def account(s):
        """What an evenly stirred cell would expect in bindings over the stretch just past, for the comparison with what happens here."""
        dt = s.clock - s.acc_t; s.acc_t = s.clock; s.msec += dt * s.c_alive
        s.exp['rib'] += dt * K_RIBO * s.c_free_m * s.c_free_ribo / s.sp.n_rna; s.exp['deg'] += dt * K_DEG * s.c_free_m * s.c_free_deg / s.sp.n_rna; s.exp['gene'] += dt * s.c_kfree * s.c_free_rp / s.sp.n_rnap
    def rebuild(s):
        """The list of what is free to move, made again whenever something binds or lets go."""
        if hasattr(s, 'mP'): s.account(); s.sync()
        fr = np.flatnonzero(s.rp_gene < 0); fm = np.flatnonzero(s.m_state[:s.nm] == 0); s.mK = len(fr)
        s.mId = np.concatenate([fr, fm]); s.mP = np.concatenate([s.rp_site[fr], s.m_site[fm]]).astype(np.int32)
        s.mOff = np.concatenate([np.zeros(len(fr), np.int32), np.full(len(fm), N3, np.int32)]); s.mQ = np.concatenate([np.full(len(fr), s.q_rnap), s.q_rna[s.m_gene[fm]]]); s.mOmq = 1 - s.mQ
        s.c_free_m = len(fm); s.c_free_rp = len(fr); s.c_free_ribo = int((s.ribo_busy < 0).sum()); s.c_free_deg = int((s.deg_busy < 0).sum())
        s.c_kfree = float(s.g_k[s.g_busy < 0].sum()); s.c_alive = int((s.m_state[:s.nm] != 3).sum())
    # ---- one move of the slow particles (polymerases and messages), and what follows from where they land
    def mstep(s):
        P = s.mP
        if len(P):
            r = s.rng.random((4, len(P))); off = s.mOff; allow = s.sp.allow
            for ax in range(3):
                ra = r[ax]; new = P + ((ra < s.mQ).astype(np.int32) - (ra > s.mOmq)) * STR[ax]; P = np.where(allow[off + new], new, P)
            s.mP = P; hit = np.flatnonzero(r[3] < s.psite[off + P])
            if len(hit): s.react(hit)
        s.clock += s.mtau
        while s.heap and s.heap[0][0] <= s.clock: s.fire(heapq.heappop(s.heap))
    def react(s, hit):
        change = False
        for i in hit:
            site = int(s.mP[i]); pid = int(s.mId[i])
            if i < s.mK:                              # a polymerase in a box with a free gene
                fr = [g for g in s.genes_at.get(site, ()) if s.g_busy[g] < 0]
                if not fr or s.rp_gene[pid] >= 0: continue
                pm = max(s.g_p[g] for g in fr)
                for g in fr:
                    if s.rng.random() < s.g_p[g] / pm:
                        s.g_busy[g] = pid; s.rp_gene[pid] = g; s.g_token[g] += 1; s.gene_site_p(site); s.n['gene'] += 1; change = True
                        w = s.rng.exponential(1.0 / s.k_now[g])
                        if s.clock + w < s.t + 1: heapq.heappush(s.heap, (s.clock + w, 0, g, int(s.g_token[g])))
                        break
            elif s.m_state[pid] == 0:
                j = int(s.ribo_at[site]); k = int(s.deg_at[site])
                if j >= 0 and s.ribo_busy[j] < 0:     # a message in a free ribosome's box
                    s.ribo_busy[j] = pid; s.m_state[pid] = 1; s.psite[N3 + site] = 0.0; s.n['rib'] += 1; change = True
                    heapq.heappush(s.heap, (s.clock + s.rng.exponential(1.0 / s.k_tl3[s.m_gene[pid]]), 1, j, 0))
                elif k >= 0 and s.deg_busy[k] < 0:    # a message in a free degradosome's box
                    s.deg_busy[k] = pid; s.m_state[pid] = 2; s.psite[N3 + site] = 0.0; s.n['deg'] += 1; change = True
                    heapq.heappush(s.heap, (s.clock + s.rng.exponential(1.0 / s.k_deg3[s.m_gene[pid]]), 2, k, 0))
        if change: s.rebuild()
    def fire(s, ev):
        T, kind, j, token = ev; c = s.cost; nG = s.nG
        if kind in (0, 4):                            # a gene has been read to its end (0), or its polymerase let go (4)
            g = j
            if s.g_busy[g] < 0 or s.g_token[g] != token: return
            pid = int(s.g_busy[g]); s.g_busy[g] = -1; s.rp_gene[pid] = -1; s.rp_site[pid] = s.g_end[g] if kind == 0 else s.g_start[g]; s.gene_site_p(int(s.g_start[g]))
            if kind == 4: s.n['off'] += 1
            else:
                c['ATP_trsc'] += s.g_len[g]; s.ntp += s.g_base[g]
                if g < nG: s.new_message(g, int(s.g_end[g]), s.clock); s.n['made'] += 1
                elif s.R[g - nG]['product']: s.y[s.ix[s.R[g - nG]['product']]] += 1; s.n['trna'] += 1
                else: s.rrna_made += 1; s.n['rrna'] += 1
        elif kind == 1:                               # a ribosome has finished a protein: the message is free again, where it is
            pid = int(s.ribo_busy[j]); g = int(s.m_gene[pid]); s.ribo_busy[j] = -1; s.m_state[pid] = 0; s.m_reads[pid] += 1; s.psite[N3 + s.sp.ribo_site[j]] = s.p_ribo
            c['ATP_translat'] += 2 * s.len_aa[g]; s.aasec += s.aacost[g]; c['FMET'] += 1; s.made[g] += 1; s.n['proteins'] += 1
            if s.G[g]['membrane']: s.new_precursor(g, int(s.sp.ribo_site[j]))
            else:
                s.add_protein(s.G[g])
                if s.mode == 'allhop': s.add_hopper(s.sp.ribo_site[j])
                elif s.mode == 'trio': s.field[s.sp.ribo_site[j]] += 1
        elif kind == 2:                               # a degradosome has taken a message apart
            pid = int(s.deg_busy[j]); g = int(s.m_gene[pid]); s.deg_busy[j] = -1; s.m_state[pid] = 3; s.psite[N3 + s.sp.deg_site[j]] = s.p_deg
            c['ATP_mRNAdeg'] += s.len_nt[g]; s.nmp += s.base[g]; s.n['broken'] += 1
            if s.m_born[pid] >= 0: s.lives.append(s.clock - s.m_born[pid]); s.reads.append(int(s.m_reads[pid]))
        elif kind == 3:                               # a SecY has put a protein into the membrane
            g = int(s.secy_busy[j]); s.secy_busy[j] = -1; c['ATP_transloc'] += int(s.len_aa[g] / 10); s.add_protein(s.G[g]); s.n['inserted'] += 1
            if s.mode == 'allhop': s.secy_p[s.sp.secy_site[j]] = s.p_secy
        elif kind == 5:                               # a new membrane protein meets a SecY (when the proteins are not hopped)
            g, born, want = token; fr = np.flatnonzero(s.secy_busy < 0)
            if not len(fr): heapq.heappush(s.heap, (s.clock + s.rng.exponential(s.sp.n_rna / K_SECY / 66), 5, 0, (g, born, -1)))
            else: s.take(want if want >= 0 and s.secy_busy[want] < 0 else int(s.rng.choice(fr)), g, born)
        if kind in (0, 1, 2, 4): s.rebuild()
    def take(s, k, g, born): s.secy_busy[k] = g; s.capt.append(s.clock - born); heapq.heappush(s.heap, (s.clock + s.rng.exponential(1.0 / s.k_loc3[g]), 3, int(k), 0))
    def new_precursor(s, g, site):
        """A membrane protein leaves its ribosome and has to meet a free SecY in the shell."""
        if s.mode == 'allhop': s.pre_site = np.append(s.pre_site, np.int32(site)); s.pre_gene.append((g, s.clock)); return
        fr = np.flatnonzero(s.secy_busy < 0); flat = K_SECY * max(len(fr), 1) / s.sp.n_rna; E = s.rng.exponential(1.0)
        if s.mode == 'fine': heapq.heappush(s.heap, (s.clock + E / flat, 5, 0, (g, s.clock, -1))); return
        # trio: the wave computer spreads the newcomer's cloud, and the chance of meeting a free SecY is read off the cloud
        u = np.zeros(N3); u[site] = 1.0; ts = [0.0]; hs = [0.0]; clouds = [None]; H = 0.0
        for n in KNOTS:
            w = s.wave.go(u, s.q_ptn, n); cl = np.maximum(w[s.sp.secy_site[fr]], 0.0); clouds.append(cl); ts.append(n * TAU); hs.append(K_SECY * float(cl.sum()))
            if s.t // 300 > s.qdone and n == KNOTS[2]: s.qdone = s.t // 300; s.qcheck(u, n, w)      # once in five minutes the quantum machine repeats one of these passes
            dH = 0.5 * (hs[-1] + hs[-2]) * (ts[-1] - ts[-2])
            if H + dH >= E:
                k = int(fr[s.rng.choice(len(fr), p=cl / cl.sum())]) if cl.sum() > 0 else -1
                heapq.heappush(s.heap, (s.clock + ts[-2] + (E - H) / dH * (ts[-1] - ts[-2]), 5, 0, (g, s.clock, k))); return
            H += dH
        heapq.heappush(s.heap, (s.clock + ts[-1] + (E - H) / flat, 5, 0, (g, s.clock, -1)))
    # ---- every molecule hops (the authors' way): the proteins, with the authors' own step
    def add_hopper(s, site):
        if s.npp == len(s.pp): s.pp = np.concatenate([s.pp, np.zeros(4096, np.int32)])
        s.pp[s.npp] = site; s.npp += 1
    def pstep(s):
        n = s.npp; q = s.q_ptn; r = s.rng.random((3, n), dtype=np.float32); ok = s.sp.ok_ptn; P = s.pp[:n]
        for ax in range(3):
            ra = r[ax]; new = P + ((ra < q).astype(np.int32) - (ra > 1 - q)) * STR[ax]; np.copyto(P, new, where=ok[new])
        if len(s.pre_site):
            P = s.pre_site; r = s.rng.random((4, len(P)))
            for ax in range(3):
                ra = r[ax]; new = P + ((ra < q).astype(np.int32) - (ra > 1 - q)) * STR[ax]; P = np.where(ok[new], new, P)
            s.pre_site = P
            for i in np.flatnonzero(r[3] < s.secy_p[P])[::-1]:
                k = int(s.secy_at[P[i]])
                if s.secy_busy[k] < 0: g, born = s.pre_gene.pop(int(i)); s.pre_site = np.delete(s.pre_site, i); s.secy_p[s.sp.secy_site[k]] = 0.0; s.take(k, g, born)
    # ---- one second of the cell
    def step(s):
        s.cost = dict(ATP_trsc=0.0, ATP_mRNAdeg=0.0, ATP_translat=0.0, ATP_transloc=0.0, FMET=0.0); s.ntp = np.zeros(4); s.nmp = np.zeros(4); s.aasec = np.zeros(20)
        ntp = np.array([s.conc(m) for m in ('M_atp_c', 'M_utp_c', 'M_ctp_c', 'M_gtp_c')])
        s.k_now = s.g_kcat / (s.g_first + (s.g_base * (0.1 / ntp)).sum(1) + s.g_len - 1)      # the speed of reading each gene, from the pools as they are
        for g in np.flatnonzero(s.g_busy >= 0):       # the genes being read: is this one finished, or let go, within the second?
            w = s.rng.exponential(1.0 / s.k_now[g]); off = s.rng.exponential(1.0 / R_OFF)
            if min(w, off) < 1.0: heapq.heappush(s.heap, (s.t + min(w, off), 0 if w < off else 4, int(g), int(s.g_token[g])))
        steps = int(round(1.0 / s.mtau))
        if s.mode == 'allhop':
            for k in range(steps):
                s.pstep(); s.mstep()
                if s.t == 0 and k + 1 in MARKS: s.share.append((round((k + 1) * TAU * 1000, 2), float((s.sp.kind[s.pp[:s.npp]] == 3).mean())))
                if (k & 127) == 0 and s.deadline and time.time() > s.deadline: s.partial = (k + 1) / steps; return False
        else:
            for k in range(steps):
                s.mstep()
                if (k & 511) == 0 and s.deadline and time.time() > s.deadline: s.partial = (k + 1) / steps; return False
        s.clock = float(s.t + 1)
        while s.heap and s.heap[0][0] <= s.clock: s.fire(heapq.heappop(s.heap))
        if s.mode == 'trio':                          # the wave computer carries all the proteins on as one field: one pass for the second
            s.field = s.wave.go(s.field, s.q_ptn, 33334); v = s.field[s.sp.ok_ptn]; s.uneven = max(s.uneven, float(v.max() / v.min() - 1))
        s.finish(); return True
    def finish(s):
        """The chemistry for the same second and the bills, as in the stirred cell (cell_life.py)."""
        cost = s.cost
        def pay(key, amount, src, dst=()):
            due = amount + s.unpaid.get(key, 0.0); p = min(due, s.y[s.ix[src]]); s.y[s.ix[src]] -= p; s.unpaid[key] = due - p
            for m in dst: s.y[s.ix[m]] += p
        s.src[s.costix] = s.aasec; s.M.enzymes(s.protein_view(), s.V); s.f = 1000.0 / (NA * s.V)
        s.y = np.maximum(odeint(s.rhs, s.y, [0.0, 1.0], Dfun=s.jac, rtol=s.rtol, atol=s.atol, mxstep=20000)[-1], 0.0)
        s.flux = s.M.rates(s.y[:s.M.n] * s.f)
        pay('translat', cost['ATP_translat'], 'M_gtp_c', ('M_gdp_c', 'M_pi_c'))
        for k in ('ATP_trsc', 'ATP_mRNAdeg', 'ATP_transloc'): pay(k, cost[k], 'M_atp_c', ('M_adp_c', 'M_pi_c'))
        for i, m in enumerate(('M_atp_c', 'M_utp_c', 'M_ctp_c', 'M_gtp_c')): pay('ntp' + m, s.ntp[i], m, ('M_ppi_c',))
        for i, m in enumerate(('M_amp_c', 'M_ump_c', 'M_cmp_c', 'M_gmp_c')): s.y[s.ix[m]] += s.nmp[i]
        pay('fmet', cost['FMET'], 'M_fmettrna_c', ('M_trnamet_c',))
        lip = sum(s.y[s.ix[m]] * a for m, a in AREA.items()) * 0.513; pv = s.prot           # the chemistry's volume follows the membrane, as in the authors' 3D program; the grid's shape does not
        memb = sum(pv.get('M_PTN_' + t + '_c', 0.0) for t in s.memlist if t != 'JCVISYN3A_0779') + s.y[s.ix['ptsg']] + s.y[s.ix['ptsg_P']]
        s.SA = int(round(lip)) + int(memb * 28.0); r = min(math.sqrt(s.SA / 4 / math.pi) * 1e-9, 255e-9); s.V = (4 / 3) * math.pi * r ** 3 * 1000
        s.t += 1; s.account()
        s.rows.append((s.t, round(time.time() - s.wall0, 2), s.c_alive, int((s.m_state[:s.nm] == 0).sum()), int((s.ribo_busy >= 0).sum()), int((s.rp_gene >= 0).sum()), int((s.deg_busy >= 0).sum()),
                       int((s.secy_busy >= 0).sum()), round(float(s.conc('M_atp_c')), 3), round(float(s.flux[s.M.order.index('PGI')]), 4), s.n['made'], s.n['broken'], s.n['proteins'], s.n['inserted'], s.n['rib'], s.n['deg'], s.n['gene'],
                       round(s.exp['rib'], 1), round(s.exp['deg'], 1), round(s.exp['gene'], 1), round(s.msec, 1)))
    def result(s):
        w, q = s.wave, s.q
        return dict(mode=s.mode, t=s.t, partial=s.partial, wall=time.time() - s.wall0, rows=s.rows, n=dict(s.n), capt=list(s.capt), lives=list(s.lives), reads=list(s.reads), share=s.share,
                    moving=len(s.mP), nptn=s.nptn0, cloud=getattr(s, 'cloud', None), uneven=s.uneven, qdiff=s.qdiff, wave=(w.passes, w.loops, w.seconds, len(w.walls)) if w else None, q=(q.passes, q.seconds, q.gates) if q else None,
                    sites=(s.sp.n_rna, s.sp.n_rnap, len(s.sp.shell)), messages0=s.messages0, hopping=getattr(s, 'npp', 0))
COLS = ('t', 'wall', 'messages', 'free', 'ribo', 'rnap', 'deg', 'secy', 'atp', 'pgi', 'made', 'broken', 'proteins', 'inserted', 'rib', 'degb', 'gene', 'x_rib', 'x_deg', 'x_gene', 'msec')
