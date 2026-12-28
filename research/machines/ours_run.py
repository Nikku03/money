"""One real job of ours done by all three machines: who moved with whom (the pond's partners), on the
scan's own stocks at the close of 2026-12-24, and then 'find the best of 4,096' as the desk's kind search does.
Nothing here is a test, a declaration or a forecast: it only counts the work each machine does."""
import json, sys, time, types, numpy as np
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
sys.modules.setdefault("torch", types.ModuleType("torch"))
import wave_run as W
from two_lib import One
from brain import connect, shocks
from brain.bank import Bank

ASOF, N, YEAR = "2026-12-24", 128, 250
scan = json.load(open("research/scans/2026-12-24.json"))
rows = scan["rows"] if isinstance(scan, dict) else scan
tick = sorted(rows)[:N]
b = connect.cached_book(Bank(), tick, ASOF, YEAR)
E, beta = connect.residuals(b["R"], b["m"])
ok = ~np.isnan(E).any(axis=0)
E = E[:, ok]; names = [t for t, k in zip(tick, ok) if k]
n = E.shape[1]
Z = (E - E.mean(0)) / E.std(0)                      # each stock's year, in its own usual days
print(f"{n} stocks of the scan, {E.shape[0]} sessions each (the close of {ASOF}).")

# --- the CPU: the whole table of who moved with whom
t0 = time.time(); C = (Z.T @ Z) / Z.shape[0]; cpu_s = time.time() - t0
mult = Z.shape[0] * n * n
print(f"CPU   : the {n}x{n} table in {cpu_s*1000:.1f} ms ({mult:,} multiplications).")

# --- the wave computer: one pass scores one stock against ALL the others
x = Z[:, 0] / np.linalg.norm(Z[:, 0])
A = np.zeros((256, 256)); A[:n, :Z.shape[0]] = (Z.T / Z.shape[0])      # the job as one matrix, padded to 256 channels
dev = W.any_matrix(A)                                                   # the mesh the light would be set to
t0 = time.time(); y = W.device(dev, np.r_[Z[:, 0], np.zeros(256 - Z.shape[0])]); wave_s = time.time() - t0
off = np.abs(np.real(y[:n]) - (Z.T @ Z[:, 0]) / Z.shape[0]).max()
print(f"WAVE  : one pass of light scored {names[0]} against all {n} stocks at once, off the CPU's answer by {off:.1e}")
print(f"        (256 channels of hardware; the twin took {wave_s*1000:.0f} ms here, the real thing would be one pass).")
print(f"        The whole table needs {n} such passes, one per stock, on {256} channels.")

# --- the quantum machine: find the best of 4,096 without looking at all of them
pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
score = np.array([C[i, j] for i, j in pairs])
K = 8192; s = np.zeros(K); s[:len(score)] = score                        # 4,096 things to search = 12 units
best_cpu = int(np.argmax(s))
rng = np.random.default_rng(0); looks = []
for trial in range(20):                                                  # Durr-Hoyer, as experiment 56 ran it
    cur = int(rng.integers(K)); seen = 1
    while True:
        better = np.flatnonzero(s > s[cur])
        if better.size == 0: break
        rounds = max(1, int(np.pi / 4 * np.sqrt(K / better.size)))
        seen += rounds
        cur = int(rng.choice(better))
        if seen > 400: break
    looks.append(seen)
    assert s[cur] == s[best_cpu]
print(f"QUANTUM: found the most-linked of {K:,} pairs in all 20 tries, a mean {np.mean(looks):.0f} looks "
      f"against the CPU's {K:,} (13 units hold the 8,192).")
print(f"         The pair it found: {names[pairs[best_cpu][0]]} and {names[pairs[best_cpu][1]]}, "
      f"moving together {s[best_cpu]:.2f}.")
m = One(13, seed=0); [m.mix(u) for u in range(13)]; t0 = time.time(); m.run()
print(f"         (13 units on the simulator: {len(m.G)} gates, {time.time()-t0:.2f} s, "
      f"unit 0 reads 1 with chance {m.chance(0)['chance']:.3f}.)")
print(f"         But putting those {K:,} measured numbers INTO the machine takes {K:,} steps of its own: "
      f"the saving is in the looking, not in the loading.")
