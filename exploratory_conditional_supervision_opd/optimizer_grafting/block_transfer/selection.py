"""First-order block and global chord searches. Columns are two signed slopes and cosine."""
import numpy as np

def value(a, b, c, alpha):
    t = 1 - alpha
    return (t*a + alpha*b) / np.sqrt(t*t + alpha*alpha + 2*t*alpha*c)

def fit(stats):
    a,b,c = np.array(stats)[:,:3].T
    if np.any(c < -1e-6) or np.any(c > 1.000001):
        raise ValueError("Adam and momentum direction cosines out of range")
    c = c.clip(0,1)
    left, right = b-c*a, c*b-a
    interior = (left > 0) & (right < 0)
    alpha = (b > a).astype(float)
    alpha[interior] = left[interior]/(left[interior]-right[interior])
    peak = value(a,b,c,alpha)
    grid = np.linspace(0,1,4097)
    curve = value(a[:,None],b[:,None],c[:,None],grid)
    total = curve.sum(axis=0)
    i = int(total.argmax())
    bound = np.maximum(curve[:,:-1],curve[:,1:])
    for j,t in enumerate(alpha):
        interval = min(int(t*4096),4095)
        bound[j,interval] = max(bound[j,interval],peak[j])
    return alpha, float(grid[i]), dict(S1=float(total[i]),S1_upper=float(bound.sum(axis=0).max()),
                                        S2=float(peak.sum()), S3=float(np.sum(np.array(stats)[:,3])))
