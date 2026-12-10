from ground_lib import *
for n in (8, 12):
    for delta in (0., 1.):
        ex = exact_full(n, delta); row = []
        for rule in (False, True):
            c = Chain(n, delta, rule)
            for _ in range(4): c.sweep(64)
            row.append((c.energy() - ex, c.numbers(), c.ups()))
        print(f"n={n} delta={delta}: exact {ex:.10f}" + (f" (formula {exact_xx(n):.10f})" if delta == 0 else "") + f" | no rule: error {row[0][0]:+.1e}, {row[0][1]} numbers, ups {row[0][2]:.6f} | rule: error {row[1][0]:+.1e}, {row[1][1]} numbers, ups {row[1][2]:.6f}")
