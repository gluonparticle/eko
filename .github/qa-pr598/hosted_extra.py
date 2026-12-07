"""Independent review checks for the polarized space-like matching coefficients.

Run with the candidate ekore-rs wheel, NumPy, mpmath and the legacy Python EKO
dependencies installed. Set PYTHONPATH=src if EKO is not installed.
"""

import mpmath as mp
import numpy as np
from ekore.operator_matrix_elements.polarized import space_like as reference
from ekore_rs import Cache, ome_ps

RTOL = 1e-13
ATOL = 1e-14


def check(actual, expected, context):
    np.testing.assert_allclose(
        actual, expected, rtol=RTOL, atol=ATOL, equal_nan=False, err_msg=context
    )


def test_complex_moments():
    """Check every entry at reproducible complex moments, including small and large N."""
    rng = np.random.default_rng(598)
    moments = list(rng.uniform(0.1, 45, 128) + 1j * rng.uniform(-30, 30, 128))
    moments.extend([1e3 + 1e3j, 1e-6 - 1e-6j])
    worst = 0.0
    for i, moment in enumerate(moments):
        n = complex(moment)
        nf = 3 + i % 4
        scale = float(rng.uniform(-5, 5))
        cache = Cache(n)
        for actual, expected in (
            (ome_ps.A_singlet(2, cache, nf, scale), reference.A_singlet((2, 0), n, nf, scale)),
            (ome_ps.A_non_singlet(2, cache, nf, scale), reference.A_non_singlet((2, 0), n, scale)),
        ):
            check(actual, expected, f"N={n}, nf={nf}, L={scale}")
            error = np.abs(actual - expected) / (ATOL + RTOL * np.abs(expected))
            worst = max(worst, error.max())
    print(f"{len(moments)} parity points passed, largest fraction of tolerance {worst:.4g}")


def test_near_pole():
    """Compare the two-loop gq entry with the unrearranged Eq. (175) at L=0."""
    with mp.workdps(80):
        for imag in (1e-2, 1e-4, 1e-8, 1e-10, -1e-10):
            n = mp.mpc(-1, imag)
            p = n + 1
            s1 = mp.digamma(p) + mp.euler
            s2 = mp.zeta(2) - mp.polygamma(1, p)
            expected = (mp.mpf(2) / 3) * (n + 2) * (
                8 * (22 + 41 * n + 28 * n**2) / (27 * n * p**3)
                - 8 * (2 + 5 * n) * s1 / (9 * n * p**2)
                + 4 * (s1**2 + s2) / (3 * n * p)
            )
            actual = ome_ps.A_singlet(2, Cache(complex(n)), 4, 0.0)[1, 0, 1]
            check(actual, complex(expected), f"gq at N={n}")
    print("Five near-pole comparisons passed against the 80-digit expression.")


def buza_kernel(z):
    """Buza et al., hep-ph/9608342, Eq. (A.4), with C_F T_F factored out."""
    logz = mp.log(z)
    li2 = mp.polylog(2, 1 - z)
    zeta2 = mp.zeta(2)
    nielsen = (mp.zeta(3) + logz**2 * mp.log1p(-z) / 2
               + logz * mp.polylog(2, z) - mp.polylog(3, z))
    return ((1 + z) * (32 * nielsen + 16 * logz * li2 - 24 * zeta2 * logz - 4 * logz**3 / 3)
            + 20 * (1 - z) * (2 * li2 - 3 * zeta2) - (2 - 6 * z) * logz**2
            - (12 + 60 * z) * logz - 72 * (1 - z))


def test_buza_mellin_integral():
    """Integrate the original z-space pure-singlet kernel before converting schemes."""
    with mp.workdps(35):
        cf, tf, nf = mp.mpf(4) / 3, mp.mpf(1) / 2, 4
        worst = 0
        for n in (mp.mpf(1), mp.mpf(3), mp.mpf(5), mp.mpc(2, 0.75)):
            moment = mp.quad(lambda z: z**(n - 1) * buza_kernel(z), [0, 0.5, 1])
            # Restore the colour factor, the finite M-scheme shift and the
            # renormalization contribution in Eq. (138) of Bierenbaum et al.
            d = n * (n + 1)
            zqq = -8 * cf * tf * nf * (n + 2) * (n**2 - n - 1) / d**3
            gamma_qg = -4 * tf * (n - 1) / d
            gamma_gq = -2 * cf * (n + 2) / d
            expected = cf * tf * moment + zqq + mp.zeta(2) * gamma_qg * gamma_gq / 2
            actual = ome_ps.A_singlet(2, Cache(complex(n)), nf, 0.0)[1, 2, 1]
            check(actual, complex(expected), f"heavy singlet at N={n}")
            worst = max(worst, abs(expected - actual))
    print(f"Four independent Mellin integrals passed, largest absolute error {float(worst):.3g}")


if __name__ == "__main__":
    test_complex_moments()
    test_near_pole()
    test_buza_mellin_integral()
