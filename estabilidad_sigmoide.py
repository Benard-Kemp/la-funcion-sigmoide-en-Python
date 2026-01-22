import numpy as np

def sigmoid_stable(x):
    x = np.asarray(x, dtype=float)
    out = np.empty_like(x)

    pos = x >= 0
    neg = ~pos

    out[pos] = 1 / (1 + np.exp(-x[pos]))
    exp_x = np.exp(x[neg])
    out[neg] = exp_x / (1 + exp_x)

    return out

print(sigmoid_stable(50))