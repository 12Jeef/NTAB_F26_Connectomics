import warnings; warnings.filterwarnings("ignore")
import numpy as np
from sklearn.metrics import average_precision_score
from common import load, matched_auc, offdiag
d = load(); A, D, X, exc = d["A"], d["D"], d["traces"], d["exc"]
N = len(A); off = ~np.eye(N, dtype=bool)
print("A1: |corr| dmAUC vs recording length")
for m in [2, 5, 10, 20]:
    T = int(m * 60 * 6.25); C = np.abs(np.corrcoef(X[:T].T))
    print(f"  {m:2d} min: dmAUC={matched_auc(offdiag(A), offdiag(C), offdiag(D)):.4f} AP={average_precision_score(offdiag(A), offdiag(C)):.4f}")
C = np.corrcoef(X.T)
print("A4: signed corr by presynaptic class (dmAUC; >0.5 means positive corr <=> connected)")
for name, m in [("exc pre", exc[:, None] & off), ("inh pre", ~exc[:, None] & off)]:
    mm = np.broadcast_to(m, A.shape)
    print(f"  {name}: dmAUC(corr)={matched_auc(A[mm], C[mm], D[mm]):.4f} dmAUC(-corr)={matched_auc(A[mm], -C[mm], D[mm]):.4f} prev={A[mm].mean():.4f}")
print("A5: directed vs undirected labels, |corr| and -dist")
U = A | A.T
for nm, S in [("|corr|", np.abs(C)), ("-dist", -D)]:
    print(f"  {nm}: AP_dir={average_precision_score(offdiag(A), offdiag(S)):.4f} AP_undir={average_precision_score(offdiag(U), offdiag(S)):.4f} (prev dir {offdiag(A).mean():.4f}, undir {offdiag(U).mean():.4f})")
