import numpy as np, torch, math
torch.set_num_threads(4)
def feat(X, d):                                   # each input in [0,1] -> a 2-state neuron; d=4 pairs neighbours
    f = torch.stack([torch.cos(math.pi / 2 * X), torch.sin(math.pi / 2 * X)], -1)      # (B, n, 2)
    if d == 4: f = torch.einsum('bki,bkj->bkij', f[:, 0::2], f[:, 1::2]).reshape(len(X), -1, 4)
    return f
class Private(torch.nn.Module):                   # no tables: one private chain of neurons per class
    def __init__(s, sites, d, classes):
        super().__init__(); s.w = torch.nn.Parameter(torch.ones(classes, sites, d) / d ** .5 + .1 * torch.randn(classes, sites, d))
    def forward(s, f): return torch.log(torch.einsum('bkd,ckd->bck', f, s.w).abs() + 1e-6).sum(-1)
class Tables(torch.nn.Module):                    # neighbours share a table of size chi; label read in the middle
    def __init__(s, sites, d, chi, classes):
        super().__init__(); s.h = sites // 2
        s.A = torch.nn.Parameter(torch.eye(chi).repeat(sites, d, 1, 1) / d ** .5 + .05 * torch.randn(sites, d, chi, chi))
        s.L = torch.nn.Parameter(.5 * torch.randn(classes, chi, chi)); s.tau = torch.nn.Parameter(torch.tensor(5.))
        s.a = torch.nn.Parameter(torch.randn(chi)); s.b = torch.nn.Parameter(torch.randn(chi))
    def forward(s, f):
        M = torch.einsum('bkd,kdlr->bklr', f, s.A)
        l = s.a.expand(len(f), -1); r = s.b.expand(len(f), -1)
        for k in range(s.h): l = torch.einsum('bl,blr->br', l, M[:, k]); l = l / l.norm(dim=1, keepdim=True)
        for k in range(M.shape[1] - 1, s.h - 1, -1): r = torch.einsum('blr,br->bl', M[:, k], r); r = r / r.norm(dim=1, keepdim=True)
        return s.tau * torch.einsum('bl,clr,br->bc', l, s.L, r)
def mlp(n, h, classes): return torch.nn.Sequential(torch.nn.Linear(n, h), torch.nn.Tanh(), torch.nn.Linear(h, classes))
def fit(model, Xtr, ytr, evals, epochs, lr, batch=128, seed=0):
    g = torch.Generator().manual_seed(seed); opt = torch.optim.Adam(model.parameters(), lr=lr)
    for ep in range(epochs):
        for idx in torch.randperm(len(Xtr), generator=g).split(batch):
            opt.zero_grad(); torch.nn.functional.cross_entropy(model(Xtr[idx]), ytr[idx]).backward(); opt.step()
    with torch.no_grad(): return [float((model(X).argmax(1) == y).float().mean()) for X, y in evals]
count = lambda m: sum(p.numel() for p in m.parameters())
