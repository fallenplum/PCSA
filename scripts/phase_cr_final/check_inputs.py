"""Read-only CR-Final schema checks and small algebra tests. No training."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np

RANKS = (1, 2, 4, 8, 16)
SEEDS = (7, 42, 123, 2024, 3407)

def projectors(q_fit):
    """One seed, fold, prefix and phase. Pass only eligible fit rows."""
    q = np.asarray(q_fit, dtype=np.float64)
    if q.ndim != 2 or q.shape[1] != 16 or not len(q) or not np.isfinite(q).all():
        raise ValueError("Need finite [n_fit_valid,16]")
    ev, u = np.linalg.eigh((q.T @ q) / len(q))
    u, ev = u[:, ::-1], ev[::-1]
    return ev, {k: u[:, :k] @ u[:, :k].T for k in RANKS}

def readout(dh, q, proj):
    """One prefix and phase. dh [N,8,16,16], q [N,16]."""
    return np.einsum("nhpd,nd->nhp", np.asarray(dh, float),
                     np.asarray(q, float) @ proj.T, optimize=True)

def small_tests():
    r = np.random.default_rng(2026)
    q = r.normal(size=(51,16))
    h = r.normal(size=(51,8,16,16))
    eig, pp = projectors(q[:40])
    assert np.all(np.diff(eig) <= 1e-12)
    for k,p in pp.items():
        np.testing.assert_allclose(p @ p, p, atol=1e-12)
        np.testing.assert_allclose(p, p.T, atol=1e-12)
        assert np.linalg.matrix_rank(p) == k
        assert readout(h,q,p).shape == (51,8,16)
        _, u = np.linalg.eigh(p)
        v = u[:, -k:] * r.choice([-1,1], size=k)
        np.testing.assert_allclose(v @ v.T, p, atol=1e-12)
    np.testing.assert_allclose(readout(h,q,pp[16]), np.einsum("nhpd,nd->nhp",h,q),atol=1e-11)
    # The paired mean of projected products can differ from projecting paired means.
    hh = np.array([[1.,1.],[-1.,-1.]])
    cc = np.array([[1.,-1.],[-1.,1.]])
    assert np.all((hh*cc).sum(1) == 0) and (hh[:,0]*cc[:,0]).mean() == 1
    # Weighted, variable-length multi-knot ridge with an unpenalized intercept block.
    n,f,k = 7,4,3
    z = r.normal(size=(n,f))
    t = [r.normal(size=(2+i,k)) for i in range(n)]
    a = np.vstack([np.kron(z[i:i+1],t[i])/np.sqrt(n*len(t[i])) for i in range(n)])
    b = np.vstack([v/np.sqrt(n*len(v)) for v in t])
    x = np.hstack((a,b))
    s = a.T@a-(a.T@b)@np.linalg.pinv(b.T@b)@(b.T@a)
    eig = np.maximum(0,np.linalg.eigvalsh(s))
    for lam in (0.001,0.01,0.1):
        pen = np.diag(np.r_[np.full(f*k,lam/k),np.zeros(k)])
        direct = np.trace(x@np.linalg.pinv(x.T@x+pen)@x.T)
        reduced = np.linalg.matrix_rank(b)+np.sum(eig/(eig+lam/k))
        np.testing.assert_allclose(direct,reduced,rtol=1e-9,atol=1e-9)
    y,g,m,bx = r.normal(size=(4,40))
    w = r.random(40)
    diff = (g+w*(m-g)-y)**2-(g+w*(bx-g)-y)**2
    rhs = 2*w*(y-g)*(bx-m)-w*w*((bx-g)**2-(m-g)**2)
    np.testing.assert_allclose(diff,rhs,atol=1e-12)
    print("PASS synthetic projection, non-identifiability, EDF, mixture identity")

def audit(root):
    prefix = (578,4,5)
    need = dict(avail_re=prefix,q_self=prefix+(16,),F_nat=prefix+(128,))
    for key in ("dH_full","dH_rec","dH_mid","dH_old7"):
        need[key] = prefix+(8,16,16)
    good = 0
    for fold in range(5):
        for seed in SEEDS:
            path = root/f"extract_f{fold}_s{seed}.npz"
            try:
                meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
                if (meta["fold"],meta["seed"]) != (fold,seed):
                    raise ValueError("unit mismatch")
                digest = hashlib.sha256()
                with path.open("rb") as stream:
                    for buf in iter(lambda:stream.read(1<<20),b""):
                        digest.update(buf)
                if digest.hexdigest() != meta["npz_sha256"]:
                    raise ValueError("sha mismatch")
                with np.load(path,allow_pickle=False) as ar:
                    for key,shape in need.items():
                        v = ar[key]
                        if v.shape != shape or not np.isfinite(v).all():
                            raise ValueError(f"bad {key}: {v.shape}")
                        del v
                    extras = sorted(k for k in ar.files if k not in need)
                print(path.name, "OK", extras)
                good += 1
            except Exception as exc:
                print(path.name, "CHECK", str(exc))
    print("archive units verified",good,"/ 25")
    return good

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root",type=Path)
    args = ap.parse_args()
    small_tests()
    if args.root is not None and audit(args.root) != 25:
        raise SystemExit(2)
