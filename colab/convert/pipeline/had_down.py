"""Runtime ("online") Hadamard on the ffn_down input, QuaRot-style.

ffn_down's input u = SiLU(gate) * up (6144-dim) cannot be rotated offline because of the nonlinearity,
so the engine applies a fixed orthogonal transform at runtime instead:
    y = W_down u = (W_down Hd) (Hd^T u)
The quantizer works on W' = W_down Hd with Hessian H' = Hd^T H Hd; the engine computes Hd^T u with a fast transform.

Hd = (H12 kron H512) diag(s) / sqrt(6144), s = random +-1 (seeded), H12 = Paley-I Hadamard of order 12.
For fake-quant evaluation in llama.cpp the effective weight Q(W') Hd^T is stored (mathematically identical).

Index convention for the fast transform (used by trit-rs), computing the row vector u @ Hd (= (Hd^T u)^T):
view u as a (12, 512) row-major array (u[i*512 + j]); apply H12^T along axis 0 (out[i'] = sum_i H12[i, i'] x[i])
and the Sylvester H512 along axis 1 (symmetric, a standard fast Walsh-Hadamard transform), THEN multiply
elementwise by s and scale by 1/sqrt(6144).  H12 is not symmetric, so the transpose matters.
"""
import numpy as np
from scipy.linalg import hadamard

N = 6144
SEED = 1234


def paley12():
    q = 11
    res = {(x * x) % q for x in range(1, q)}
    chi = lambda a: 0 if a % q == 0 else (1 if a % q in res else -1)
    Qm = np.array([[chi(j - i) for j in range(q)] for i in range(q)], dtype=np.float64)
    S = np.zeros((12, 12))
    S[0, 1:] = 1
    S[1:, 0] = -1
    S[1:, 1:] = Qm
    H = S + np.eye(12)
    assert np.allclose(H @ H.T, 12 * np.eye(12))
    return H


def signs(seed=SEED):
    return np.random.default_rng(seed).choice([-1.0, 1.0], size=N)


def matrix(seed=SEED):
    """Dense orthogonal Hd (6144x6144, float64)."""
    return np.kron(paley12(), hadamard(512).astype(np.float64)) * signs(seed)[None, :] / np.sqrt(N)


def transform_T(u, seed=SEED):
    """Fast Hd^T u for u of shape (..., 6144); reference for the Rust kernel."""
    u = np.asarray(u, dtype=np.float64)
    x = u.reshape(*u.shape[:-1], 12, 512)
    x = np.einsum("ki,...kj->...ij", paley12(), x)          # (H12^T x) along the 12-axis
    x = x @ hadamard(512).astype(np.float64)                   # H512 symmetric
    return x.reshape(u.shape) * signs(seed) / np.sqrt(N)


def rotate_weight(W, Hd):
    """W' = W Hd for W (out, 6144)."""
    return (np.asarray(W, np.float64) @ Hd).astype(np.float32)


def rotate_hessian(H, Hd):
    return (Hd.T @ np.asarray(H, np.float64) @ Hd).astype(np.float32)


def unrotate_weight(Wq, Hd):
    """Effective weight in the original basis for fake-quant GGUFs: Q(W') Hd^T."""
    return (np.asarray(Wq, np.float64) @ Hd.T).astype(np.float32)


if __name__ == "__main__":
    Hd = matrix()
    print("orthogonal:", np.allclose(Hd.T @ Hd, np.eye(N), atol=1e-10))
    u = np.random.default_rng(0).standard_normal((3, N))
    print("fast == dense:", np.allclose(transform_T(u), u @ Hd, atol=1e-10))
