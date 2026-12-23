"""Every scan stock's daily open, close, adjusted close and volume since 2010, and the VIX, from the bank.

    python research/wholemarket/panel_build.py OUT_DIR SCAN_DATE

Writes panel.npz and vix.npy to OUT_DIR. They hold Yahoo's prices: keep them out of git.
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from brain import shocks
from brain.bank import Bank

COLS = ("open", "close", "adjclose", "volume")


def calendar(last: str) -> tuple[np.ndarray, np.ndarray]:
    cal, _, vix = shocks.market(Bank().view())
    cal = np.asarray(cal).astype(str)
    k = (cal >= "2010-01-04") & (cal <= last)
    return cal[k], np.asarray(vix, float)[k]


def part(job: tuple[list, str]) -> tuple[list, np.ndarray]:
    names, last = job
    view, cal = Bank().view(), calendar(last)[0]
    out = np.full((4, len(cal), len(names)), np.nan, np.float32)
    for j, t in enumerate(names):
        df = shocks._series(view, t)
        if df is not None and len(df):
            for k, c in enumerate(COLS):
                out[k, :, j] = shocks._aligned(df, c, cal)
    return names, out


def main() -> None:
    folder, last = sys.argv[1], sys.argv[2]
    names = sorted(json.load(open(f"research/scans/{last}.json"))["rows"]) + ["SPY"]
    with ProcessPoolExecutor(3) as ex:
        parts = list(ex.map(part, [(names[i::16], last) for i in range(16)]))
    ts = np.array(sum((p[0] for p in parts), []))
    x = np.concatenate([p[1] for p in parts], axis=2)
    o = np.argsort(ts)
    cal, vix = calendar(last)
    np.savez(f"{folder}/panel.npz", cal=cal.astype("U10"), t=ts[o], **{k: x[i][:, o] for i, k in enumerate("OCAV")})
    np.save(f"{folder}/vix.npy", vix)
    print(x.shape)


if __name__ == "__main__":
    main()
