"""What was looked at once O2a-O2d had their results (docs/OPTIONS.md): the quotes' health in the test years, the four
readings by year, and with every buy-sell gap let in. After the fact; nothing here was declared.

    PYTHONPATH=. python research/options/after_test.py
"""
from collections import Counter

import numpy as np

from brain import freedata, optsize
from brain.research import optiontest as ot

P, _, left, _ = optsize.load(*ot.TEST)
year = np.array([freedata.iso(d)[:4] for d in P["sess"]])
print("left out:", left)
print("sessions with quotes:", dict(Counter(freedata.iso(d)[:4] for d in np.unique(P["sess"]))))
for y in ("2024", "2025", "2026"):
    m = year == y
    print(f"{y}: call - put + strike against the close, middle pair {np.median(P['parity'][m]):.4f}; "
          f"two price sources agree on {P['agree'][m & P['bank']].mean():.3f}; {len(set(P['sym'][m].tolist()))} stocks")
R, _ = ot.rows(ot.TEST)
for tid in ot.IDS:
    r = R[ot.SETTING[tid]]
    yr = np.array([freedata.iso(int(d))[:4] for d in r["sess"]])
    for y in ("2024", "2025", "2026"):
        m = ot.evaluate({k: v[yr == y] for k, v in r.items()}, tid, n_flip=999, n_placebo=0)
        print(f"{tid} {y}: {m['stat']:+.3f} (above zero in {m['months_positive']} of {m['months']} months); options "
              f"{m['priced']:.4f}, we {m['said']:.4f}, paid {m['paid']:.4f}; ranks: options {m['rank_priced']:+.3f}, "
              f"we {m['rank_said']:+.3f}")
ot.GAP = dict.fromkeys(ot.IDS, np.inf)
for tid in ot.IDS:
    m = ot.evaluate(R[ot.SETTING[tid]], tid, n_flip=999, n_placebo=0)
    print(f"every gap, {tid}: {m['stat']:+.3f} (above zero in {m['months_positive']} of {m['months']} months)")
