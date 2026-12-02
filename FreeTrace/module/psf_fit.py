"""Sub-pixel fit of the detected spots.

Each spot is fitted with an elliptical Gaussian on a flat background, by least squares on the raw pixel values of
its window (with Gaussian noise of the same standard deviation in every pixel, this is the maximum-likelihood
estimate):

    model      I(x, y) = B + exp(a x^2 + b x + c y^2 + d y + e x y + f)
               x = column, y = row, both 0 at the centre pixel of the window
    minimise   S = sum over the pixels of the window of (I - model)^2
    with       Levenberg-Marquardt, in double precision, the spots of a call together

Steps, per spot (window of m x m pixels, PSF width s given by the user):
  0. The pixel values are rescaled to 0 .. 1 (darkest pixel 0, brightest 1), so that the iteration does not depend
     on the units of the image. A, B and the noise are converted back at the end.
  1. Start: a round Gaussian of width s at the centre pixel, standing on the darkest pixel and reaching the
     brightest one.
  2. Free fit of the 7 unknowns (a, b, c, d, e, f, B), at most MAX_PASSES passes.
  3. The free fit is a credible spot unless
       - a value is not a number, or all the pixels are equal
       - it is not a peak (a >= 0, c >= 0 or e^2 >= 4 a c)
       - it is too wide (x_var or y_var > 3 * m)
       - its centre lies beyond the outermost pixel centres of the window
       - it is a needle: narrower than a pixel along the short axis of the ellipse.
     A credible fit that has merely used all its passes is kept.
  4. A free fit that is not credible is replaced by a fit with the shape the user gave: a round Gaussian of
     width s, of which only the centre, A and B are fitted. The spot is rejected only if that centre also lies
     beyond the outermost pixel centres.
  5. A fit whose amplitude A is below MIN_AMP times the pixel range of the window is rejected: the Gaussian has
     vanished and its centre is not determined by the data.

Kept per spot: the centre, x_var, y_var, rho, the amplitude A, the background B and the standard deviation of the
noise, sqrt(S / (number of pixels - number of fitted unknowns)). The peak of the spot is A + B.

The sums of a pass are computed for all the spots of a chunk at once by the linear-algebra library, whose rounding
depends on the size of the whole array. The numbers of a spot therefore depend, in their last digits, on the other
spots fitted with it (in checks: below 1e-11 px for the centre of a spot, up to 1e-7 px for a window with noise
only), and so on the batch size: two runs with different batch sizes agree to rounding, not byte for byte.
"""
import contextlib
import threading

import numpy as np

MAX_PASSES = 50             # passes of the iteration at most; a spot stops earlier once it has converged
TOLERANCE = 1e-6            # converged: a kept step lowers S by no more than TOLERANCE * S
MIN_VAR = 1.0 / 12.0        # variance of one pixel (a uniform square of side 1): no image of a spot is narrower
MIN_AMP = 1e-6              # smallest amplitude accepted, as a fraction of the pixel range of the window
CHUNK = 2048                # spots fitted together: bounds the memory of a call with very many spots
N_UNKNOWNS = 7              # a, b, c, d, e, f and B
DAMPING_START = 1e-2        # Levenberg-Marquardt damping: divided by 10 after a kept step (not below DAMPING_MIN),
DAMPING_MIN = 1e-7          # multiplied by 10 after a refused one; a spot stops when it exceeds DAMPING_MAX
DAMPING_MAX = 1e10
EXPONENT_LIMIT = 40.0       # the exponent of the model is limited to -40 .. +40

# 1 for an unknown that is fitted, 0 for one that stays at its start value. Never modified.
FREE_ALL = np.ones(N_UNKNOWNS)
FREE_GIVEN_SHAPE = np.array([0., 1., 0., 1., 0., 1., 1.])              # a, c and e stay at the given PSF width

# The 7 x 7 system of a pass is built from sums over the pixels. The first six derivatives of the model are
# E * (x^2, x, y^2, y, x y, 1) with E = exp(...), so every product of two of them is E^2 times a monomial x^i y^j
# with i + j <= 4: 15 different sums instead of 36, and the table of derivatives is never written out.
TERM_POWERS = ((2, 0), (1, 0), (0, 2), (0, 1), (1, 1), (0, 0))         # x^i y^j of the six terms of the exponent
MONOMIALS = tuple((i, j) for i in range(5) for j in range(5 - i))      # the 15 monomials with i + j <= 4
MOMENT_PICK = np.array([[MONOMIALS.index((a[0] + b[0], a[1] + b[1])) for b in TERM_POWERS] for a in TERM_POWERS])

# The matrix products of the fit are small, and numpy's linear-algebra library is slower on them with many threads
# than with one (2 to 3 times slower on a 28-thread machine for the largest windows). The fit therefore runs its
# linear algebra on one thread while it works, and puts the setting back afterwards. This needs the package
# threadpoolctl (3.0 or later); without it the fit runs with the setting of the machine, with the same results to
# rounding. The setting belongs to the whole process, not to the calling thread: while a fit runs, the linear
# algebra of every thread of the process is on one thread. Fits running in several threads at once are counted,
# so that the setting found by the first one is put back when the last one has finished.
try:
    from threadpoolctl import ThreadpoolController
    _BLAS = ThreadpoolController()
except Exception:
    _BLAS = None
_BLAS_LOCK = threading.Lock()
_blas_users = 0             # fits that are running now
_blas_limit = None          # the limit they share


@contextlib.contextmanager
def _one_blas_thread():
    global _blas_users, _blas_limit
    if _BLAS is None:
        yield
        return
    with _BLAS_LOCK:
        if _blas_users == 0:
            _blas_limit = _BLAS.limit(limits=1, user_api='blas')
        _blas_users += 1
    try:
        yield
    finally:
        with _BLAS_LOCK:
            _blas_users -= 1
            if _blas_users == 0:
                _blas_limit.restore_original_limits()
                _blas_limit = None


def _grids(m):
    """Pixel coordinates of an m x m window (0 at the centre pixel) and the terms of the exponent at every pixel."""
    h = m // 2
    yy, xx = np.mgrid[-h:h + 1, -h:h + 1].astype(np.float64)
    x, y = xx.ravel(), yy.ravel()
    phi = np.ascontiguousarray(np.stack([x * x, x, y * y, y, x * y, np.ones_like(x)], axis=1))      # (pixels, 6)
    q15 = np.ascontiguousarray(np.stack([x ** i * y ** j for i, j in MONOMIALS], axis=1))          # (pixels, 15)
    return phi, q15


def _solve(mat, rhs):
    """Solve mat[k] t = rhs[k] for every k; a singular system gets the least-squares solution."""
    try:
        return np.linalg.solve(mat, rhs[..., None])[..., 0]
    except np.linalg.LinAlgError:
        out = np.full_like(rhs, np.nan)               # no solution -> not a number -> the step is refused
        for k in range(len(mat)):
            if np.isfinite(mat[k]).all() and np.isfinite(rhs[k]).all():
                try:
                    out[k] = np.linalg.lstsq(mat[k], rhs[k], rcond=None)[0]
                except np.linalg.LinAlgError:
                    pass
        return out


def _iterate(y, phi, q15, theta0, free):
    """Least squares of B + exp(phi . coefficients) by Levenberg-Marquardt, for all the spots given.
    y (n, pixels): pixel values; theta0 (n, 7): start values of a, b, c, d, e, f, B; free (7,): see FREE_ALL.
    One pass = one 7 x 7 linear system per spot and the value of S at the proposed step. The step is kept if S
    decreases. Returns theta (n, 7), S (n,), the passes used (n,) and whether the spot stopped before the limit (n,)."""
    theta = np.asarray(theta0, dtype=np.float64).copy()
    all_free = bool((free == 1).all())
    free_pair = free[:, None] * free[None, :]
    n, npix = y.shape

    with np.errstate(over='ignore', invalid='ignore'):
        e = np.exp(np.clip(theta[:, :6] @ phi.T, -EXPONENT_LIMIT, EXPONENT_LIMIT))
    r = y - theta[:, 6:7] - e
    cost = (r * r).sum(axis=1)
    used = np.zeros(n, dtype=np.int32)
    stopped = ~np.isfinite(cost)
    lam = np.full(n, DAMPING_START, dtype=np.float64)

    # the spots still being fitted, in compact arrays: their index, values, model, residual, pixels, damping, S
    where = np.nonzero(~stopped)[0]
    if len(where) == n:
        ta, ea, ra, ya, la, ca = theta.copy(), e, r, y, lam, cost.copy()
    else:
        ta, ea, ra, ya, la, ca = theta[where], e[where], r[where], y[where], lam[where], cost[where]
    done = 0
    for _ in range(MAX_PASSES):
        na = len(where)
        if na == 0:
            break
        mat = np.empty((na, N_UNKNOWNS, N_UNKNOWNS), dtype=np.float64)
        rhs = np.empty((na, N_UNKNOWNS), dtype=np.float64)
        mat[:, :6, :6] = ((ea * ea) @ q15)[:, MOMENT_PICK]
        edge = ea @ phi
        mat[:, :6, 6] = edge
        mat[:, 6, :6] = edge
        mat[:, 6, 6] = npix
        rhs[:, :6] = (ea * ra) @ phi
        rhs[:, 6] = ra.sum(axis=1)
        if not all_free:
            mat *= free_pair
            rhs *= free
        diag = mat.reshape(na, -1)[:, ::N_UNKNOWNS + 1]                      # a view of the diagonal of each matrix
        scale = np.maximum(diag, 1e-12 * diag.max(axis=1, keepdims=True))   # the background term keeps it above zero
        if not all_free:
            scale = np.where(free > 0, scale, 1.0)                           # an unknown that is not fitted gets a zero step
        diag += la[:, None] * scale
        with np.errstate(all='ignore'):
            trial = ta + _solve(mat, rhs)
            e_trial = trial[:, :6] @ phi.T
            np.clip(e_trial, -EXPONENT_LIMIT, EXPONENT_LIMIT, out=e_trial)
            np.exp(e_trial, out=e_trial)
            r_trial = ya - trial[:, 6:7]
            r_trial -= e_trial
            cost_trial = (r_trial * r_trial).sum(axis=1)
        better = np.isfinite(cost_trial) & (cost_trial < ca)
        converged = better & (ca - cost_trial <= TOLERANCE * ca)
        mask = better[:, None]
        np.copyto(ta, trial, where=mask)
        np.copyto(ea, e_trial, where=mask)
        np.copyto(ra, r_trial, where=mask)
        np.copyto(ca, cost_trial, where=better)
        la = np.where(better, np.maximum(la * 0.1, DAMPING_MIN), la * 10.0)
        done += 1
        stop = converged | (la > DAMPING_MAX)
        if stop.any():
            gone = where[stop]
            theta[gone], cost[gone], used[gone], stopped[gone] = ta[stop], ca[stop], done, True
            keep = ~stop
            where, ta, ea, ra, ya, la, ca = where[keep], ta[keep], ea[keep], ra[keep], ya[keep], la[keep], ca[keep]
    if len(where):
        theta[where], cost[where], used[where] = ta, ca, done
    return theta, cost, used, stopped


def _unpack(theta, cost, npix, unknowns):
    """theta (n, 7) -> centre, variances, rho, amplitude, noise, whether it is a peak, whether all are numbers."""
    a, b, c, d, e, f, _bg = theta.T
    with np.errstate(all='ignore'):
        det = 4.0 * a * c - e * e                                  # > 0 with a < 0 and c < 0: a peak, |rho| < 1
        x_mu = (e * d - 2.0 * c * b) / det                         # where the gradient of the exponent is zero
        y_mu = (e * b - 2.0 * a * d) / det
        x_var, y_var = -2.0 * c / det, -2.0 * a / det
        rho = e / (2.0 * np.sqrt(a * c))
        amp = np.exp(f + 0.5 * (b * x_mu + d * y_mu))              # value of the Gaussian at its centre
        noise_sd = np.sqrt(cost / (npix - unknowns))
        peak = (a < 0) & (c < 0) & (det > 0)
        numbers = (np.isfinite(theta).all(axis=1) & np.isfinite(cost) & np.isfinite(x_mu) & np.isfinite(y_mu)
                   & np.isfinite(x_var) & np.isfinite(y_var) & np.isfinite(amp))
    return x_mu, y_mu, x_var, y_var, rho, amp, noise_sd, peak, numbers


def _fit_chunk(raw, sigma0, m, phi, q15):
    """The fit of the spots of one chunk. raw (n, m * m): pixel values in double precision; sigma0 (n,)."""
    n = raw.shape[0]
    half = m // 2
    # 0. rescale every window to 0 .. 1
    with np.errstate(invalid='ignore'):
        lo, hi = raw.min(axis=1), raw.max(axis=1)
        scale = np.where(hi > lo, hi - lo, 1.0)                    # all pixels equal (or not a number): rejected below
        y = (raw - lo[:, None]) / scale[:, None]
    # 1. start values
    s2 = sigma0 ** 2
    y_lo, y_hi = y.min(axis=1), y.max(axis=1)
    flat = ~(y_hi > y_lo)
    a0 = np.maximum(y_hi - y_lo, 1e-6 * (y_hi - y_lo))             # a height of zero has no logarithm
    a0 = np.where(a0 > 0, a0, 1.0)
    theta0 = np.stack([-0.5 / s2, np.zeros(n), -0.5 / s2, np.zeros(n), np.zeros(n), np.log(a0), y_lo], axis=1)
    # 2. free fit
    theta, cost, used, stopped = _iterate(y, phi, q15, theta0, FREE_ALL)
    x_mu, y_mu, x_var, y_var, rho, amp, noise_sd, peak, numbers = _unpack(theta, cost, m * m, N_UNKNOWNS)
    # 3. is it a credible spot? (the last test that applies decides, as numbered here)
    a, c, e = theta[:, 0], theta[:, 2], theta[:, 4]
    with np.errstate(all='ignore'):
        root = np.sqrt((a - c) ** 2 + e * e)
        var_short = 1.0 / (-(a + c) + root)                        # variance along the short axis of the ellipse
        too_wide = (x_var > 3 * m) | (y_var > 3 * m)
        reason = np.zeros(n, dtype=np.int8)
        reason[~stopped] = 6                                       # not converged: kept
        reason[var_short < MIN_VAR] = 5                            # a needle
        reason[(np.abs(x_mu) > half) | (np.abs(y_mu) > half)] = 4  # centre beyond the outermost pixel centres
        reason[too_wide] = 3
    reason[~peak] = 2
    reason[~numbers | flat] = 1
    rejected = (reason >= 1) & (reason <= 5)
    given_shape = np.zeros(n, dtype=bool)
    # 4. not credible: fitted again with the shape the user gave
    idx = np.nonzero(rejected & ~flat)[0]
    if len(idx):
        t2, c2, u2, s2_stopped = _iterate(y[idx], phi, q15, theta0[idx], FREE_GIVEN_SHAPE)
        fx, fy, fxv, fyv, frho, famp, fnoise, _fpeak, fnum = _unpack(t2, c2, m * m, int(FREE_GIVEN_SHAPE.sum()))
        with np.errstate(invalid='ignore'):
            good = fnum & (np.abs(fx) <= half) & (np.abs(fy) <= half)
        g = idx[good]
        for dst, src in ((x_mu, fx), (y_mu, fy), (x_var, fxv), (y_var, fyv), (rho, frho), (amp, famp), (noise_sd, fnoise)):
            dst[g] = src[good]
        theta[g], cost[g] = t2[good], c2[good]
        used[idx] += u2
        stopped[idx] = s2_stopped
        given_shape[g] = True
        rejected[g] = False
    # 5. the Gaussian has vanished (amp is still in the rescaled units, where the pixel range is 1)
    with np.errstate(invalid='ignore'):
        rejected = rejected | (~rejected & (amp < MIN_AMP))
    clean = lambda v: np.where(np.isfinite(v), v, 0.0)
    with np.errstate(over='ignore', invalid='ignore'):
        model = np.exp(np.clip(theta[:, :6] @ phi.T, -EXPONENT_LIMIT, EXPONENT_LIMIT))
        model += theta[:, 6:7]
        model *= scale[:, None]
        model += lo[:, None]
    return {'x': np.where(rejected, 0.0, clean(x_mu)), 'y': np.where(rejected, 0.0, clean(y_mu)),
            'x_var': clean(x_var), 'y_var': clean(y_var), 'rho': clean(rho), 'amp': clean(amp * scale),
            'bg': clean(lo + theta[:, 6] * scale), 'noise_sd': clean(noise_sd * scale),
            'rejected': rejected, 'given_shape': given_shape, 'passes': used, 'model': model.reshape(n, m, m)}


def fit_spots(windows, psf_sigma):
    """Sub-pixel fit of every spot (see the top of this file).

    windows (n, m, m): pixel values of the window of each spot, the detection pixel at the centre (m odd).
    psf_sigma: PSF width given by the user (1 standard deviation, in pixels): one number, or one per spot.

    Returns a dict of arrays with one entry per spot (for a rejected spot only `rejected`, and x = y = 0, mean
    something: its other values are what the failed fit left):
      x, y          centre, as an offset from the centre pixel (x = column, y = row); 0 when rejected
      x_var, y_var  variances of the fitted Gaussian (pixels^2)
      rho           its correlation coefficient
      amp           amplitude A, in the units of the pixel values
      bg            background B, in the units of the pixel values
      noise_sd      standard deviation of the noise, in the units of the pixel values
      rejected      True: no credible spot was fitted
      given_shape   True: fitted with the round Gaussian of the given PSF width (step 4)
      passes        passes of the iteration used
      model         (n, m, m) the fitted model B + exp(...) at every pixel of the window
    """
    windows = np.asarray(windows)
    if windows.ndim != 3 or windows.shape[1] != windows.shape[2] or windows.shape[2] % 2 == 0:
        raise ValueError(f'the windows must be n x m x m with m odd, not {windows.shape}')
    n, m = windows.shape[0], windows.shape[2]
    sigma = np.broadcast_to(np.asarray(psf_sigma, dtype=np.float64), (n,))
    if not (np.isfinite(sigma).all() and (sigma > 0).all()):
        raise ValueError(f'the PSF width must be a number above 0, not {psf_sigma}')
    out = {key: np.zeros(n) for key in ('x', 'y', 'x_var', 'y_var', 'rho', 'amp', 'bg', 'noise_sd')}
    out['rejected'] = np.zeros(n, dtype=bool)
    out['given_shape'] = np.zeros(n, dtype=bool)
    out['passes'] = np.zeros(n, dtype=np.int32)
    out['model'] = np.zeros((n, m, m))
    if n == 0:
        return out
    phi, q15 = _grids(m)
    with _one_blas_thread():
        for first in range(0, n, CHUNK):
            part = slice(first, first + CHUNK)
            raw = windows[part].reshape(-1, m * m).astype(np.float64)
            for key, values in _fit_chunk(raw, sigma[part], m, phi, q15).items():
                out[key][part] = values
    return out
