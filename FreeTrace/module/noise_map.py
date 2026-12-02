"""Noise of the image for the detection.

The detection compares the fitted height of a spot with the noise of the image around it:

    z = i_hat / (its standard error) = i_hat * sqrt(g_squared_sum) / noise_sd
    L = (n / 2) * log(1 + z^2 / (n * DETECTION_SCALE))

n is the number of pixels of the sliding window, i_hat the height of the Gaussian PSF that best matches the window,
noise_sd the standard deviation of the noise of one pixel. A pixel is a candidate when L is above the detection
threshold: with DETECTION_SCALE = 20, a threshold of 1.0 asks for z = 6.4, 0.5 for 4.5, 2.0 for 9.1.

The noise is measured from the image itself:
1. in blocks, from the differences between neighbouring pixels (a background that changes slowly drops out); the
   pixels under the windows that the detection itself finds very bright are left out, unless such a window is a
   single bright pixel (a jump of the noise);
2. one number c per frame says how much i_hat really scatters in the frame, compared with what the pixel noise
   predicts; it is read from the quiet windows (those inside the frame, with noise, away from anything notable),
   and every z is divided by it when it stands clearly above 1 (this protects against videos whose neighbouring
   pixels are linked: smoothed, enlarged, compressed, drift-corrected). c is one number for the frame: a part of a
   frame that scatters more than the rest is not protected;
3. a window that reaches into the padding around the frame takes the larger of the noise of the image and the noise
   of the padding. Nothing else is special at the border: such a window goes through the same i_hat and the same L
   as any other (where the background is not flat at the border, the padding makes a step there, and false
   candidates can appear in the outermost pixels: a known limit).
With REMOVE_SINGLE, a very bright window that is a single bright pixel (a noisy or defective pixel, a jump of a camera
with multiplication gain) is taken out before L is computed: the height of that pixel above the rest of its window is
subtracted from every window that contains it. This acts on the pixels that are the centre of a sliding window (all
of them with shift 1). For a PSF width of about 0.7 px or less a spot IS a single pixel, and this seldom acts.

The C++ version (src/noise_map.cpp) does the arithmetic of likelihood_noise in the same order.
"""
import numpy as np

DETECTION_SCALE = 20.0        # Detection threshold 1.0 <-> z = 6.4
NOISE_BLOCK_MIN = 16          # px: smallest side of a block
NOISE_ROUNDING = 12.0         # rounding to steps of size q adds a variance of q^2 / 12 to a pixel
BRIGHT = 5.0                  # a window is "very bright" when its z is above BRIGHT x c
SINGLE = 1.3                  # a single bright pixel: centre pixel - window mean > SINGLE x z x noise sd
KEEP_SHARE = 0.25             # a block that keeps less than this share of its differences takes its neighbour's noise
ROUNDS = 2                    # how many times "very bright" is looked for and the noise read again
REMOVE_SINGLE = True          # a very bright window that is a single bright pixel is taken out before L is computed
QUIET_SHARE = 0.158655253931457     # share of a Gaussian that lies below -1 standard deviation
QUIET_MIN = 4.0               # c is read only when the quiet windows cover at least this many window areas
QUIET_SD = 0.28               # standard deviation of a reading of c: QUIET_SD / sqrt(window areas read) (independent noise, shift 1)
QUIET_SD_ONE = 1.51           # ... and never less than QUIET_SD_ONE / sqrt(windows read) (the 15.87 % point of independent values)
AGREE = 4.0                   # c is used when it stands above 1 by AGREE of its standard deviations
NOTABLE = 4.0                 # the quiet windows are far from every window with z above NOTABLE x c


def noise_block_size(window_size):
    """A block is larger than the sliding window (so that one spot cannot fill it) and at least 16 px."""
    return max(NOISE_BLOCK_MIN, 2 * int(window_size) + 2)


def _edges(n, block):
    """Starts of the blocks along one side of n pixels, and n. The last block takes what is left when that is less
    than half a block."""
    e = list(range(0, n, block))
    if n - e[-1] < block // 2 and len(e) > 1:
        e.pop()
    return e + [n]


def _spread(values, centres, n):
    """Linear interpolation of values given at `centres` to the positions 0 .. n - 1; constant beyond the first and
    the last centre. values: (k,) or (k, m); returns (n,) or (n, m)."""
    pos = np.arange(n, dtype=np.float64)
    if len(centres) == 1:
        return np.repeat(values[:1], n, axis=0)
    hi = np.clip(np.searchsorted(centres, pos, side='right'), 1, len(centres) - 1)
    lo = hi - 1
    frac = np.clip((pos - centres[lo]) / (centres[hi] - centres[lo]), 0.0, 1.0)
    if values.ndim == 1:
        return values[lo] * (1.0 - frac) + values[hi] * frac
    return values[lo] * (1.0 - frac)[:, None] + values[hi] * frac[:, None]


def _fill_from_nearest(sd, valid, needed):
    """Blocks that are not `valid` take, for the interpolation, the value of the nearest valid block (distance counted
    in blocks; when two are as near, the first in reading order). Only the blocks of `needed` are filled: the others
    are blocks of equal pixels with no other kind of block beside them, whose value is never used."""
    if valid.all() or not valid.any():
        return sd
    filled = sd.copy()
    vi, vj = np.nonzero(valid)                                  # reading order: row by row
    for i, j in zip(*np.nonzero(~valid & needed)):
        k = int(np.argmin((vi - i) ** 2 + (vj - j) ** 2))       # the first smallest
        filled[i, j] = sd[vi[k], vj[k]]
    return filled


def _box_any(mask, radius_rows, radius_cols):
    """True where `mask` is True anywhere in the box of (2 radius + 1) rows and columns around the position."""
    out = np.asarray(mask, dtype=np.int64)
    for axis, radius in ((0, int(radius_rows)), (1, int(radius_cols))):
        if radius <= 0:
            continue
        n = out.shape[axis]
        pad = [(0, 0), (0, 0)]
        pad[axis] = (radius + 1, radius)
        total = np.cumsum(np.pad(out, pad), axis=axis)
        upper = np.take(total, np.arange(2 * radius + 1, 2 * radius + 1 + n), axis=axis)
        lower = np.take(total, np.arange(0, n), axis=axis)
        out = ((upper - lower) > 0).astype(np.int64)
    return out > 0


class _BlockNoise:
    """The differences between neighbouring pixels of one frame, sorted into blocks once; the noise of the blocks can
    then be read several times, each time leaving out other pixels."""

    def __init__(self, img, window_size):
        img = np.asarray(img, dtype=np.float32).astype(np.float64)
        self.height, self.width = img.shape
        block = noise_block_size(window_size)
        re, ce = _edges(self.height, block), _edges(self.width, block)
        self.nbr, self.nbc = len(re) - 1, len(ce) - 1
        self.row_block = np.repeat(np.arange(self.nbr), np.diff(re))
        self.col_block = np.repeat(np.arange(self.nbc), np.diff(ce))
        # differences to the right (pixel (r, c) and (r, c + 1)) and downwards, kept when both pixels are in one block
        dx = (img[:, 1:] - img[:, :-1]) ** 2
        self.ok_x = self.col_block[1:] == self.col_block[:-1]
        ids_x = (self.row_block[:, None] * self.nbc + self.col_block[None, :-1])[:, self.ok_x]
        dy = (img[1:, :] - img[:-1, :]) ** 2
        self.ok_y = self.row_block[1:] == self.row_block[:-1]
        ids_y = (self.row_block[:-1, None] * self.nbc + self.col_block[None, :])[self.ok_y, :]
        self.d = np.concatenate([dx[:, self.ok_x].ravel(), dy[self.ok_y, :].ravel()])
        self.ids = np.concatenate([ids_x.ravel(), ids_y.ravel()])
        nb = self.nbr * self.nbc
        self.count_all = np.bincount(self.ids, minlength=nb).astype(np.float64)
        self.equal = np.bincount(self.ids, weights=self.d, minlength=nb) == 0     # every pixel of the block has the same value
        different = self.d[self.d > 0]
        # rounding of the frame: (step^2 / 12) for one pixel, twice that for a difference of two pixels
        self.floor = float(different.min()) * 2.0 / NOISE_ROUNDING if different.size else 0.0
        self.rc = np.array([(re[i] + re[i + 1] - 1) / 2.0 for i in range(self.nbr)])
        self.cc = np.array([(ce[j] + ce[j + 1] - 1) / 2.0 for j in range(self.nbc)])
        other = ~self.equal.reshape(self.nbr, self.nbc)
        self.needed = other | _box_any(other, 1, 1)

    def sd_map(self, exclude=None, fallback=None):
        """Noise standard deviation at every pixel: plain mean square of the differences of each block, leaving out
        those that touch a pixel of `exclude`; halved (a difference of two pixels carries twice the variance of
        one); never below the rounding of the frame; interpolated linearly between the block centres. A block that
        keeps less than KEEP_SHARE of its differences takes the value of the nearest block that keeps more; when no
        block does, `fallback` is returned. Inside a block of equal pixels the noise is 0."""
        nb = self.nbr * self.nbc
        if exclude is None:
            count = self.count_all
            total = np.bincount(self.ids, weights=self.d, minlength=nb)
        else:
            out_x = (exclude[:, 1:] | exclude[:, :-1])[:, self.ok_x].ravel()
            out_y = (exclude[1:, :] | exclude[:-1, :])[self.ok_y, :].ravel()
            use = ~np.concatenate([out_x, out_y])
            count = np.bincount(self.ids[use], minlength=nb).astype(np.float64)
            total = np.bincount(self.ids[use], weights=self.d[use], minlength=nb)
        valid = (count > 0) & (count >= KEEP_SHARE * self.count_all) & ~self.equal
        if not valid.any():
            if fallback is not None:
                return fallback
            return np.zeros((self.height, self.width))
        var = np.maximum(total / np.maximum(count, 1.0), self.floor)
        sd = np.sqrt(var / 2.0).reshape(self.nbr, self.nbc)
        filled = _fill_from_nearest(sd, valid.reshape(self.nbr, self.nbc), self.needed)
        full = _spread(_spread(filled.T, self.cc, self.width).T, self.rc, self.height)
        if self.equal.any():
            full[self.equal.reshape(self.nbr, self.nbc)[self.row_block][:, self.col_block]] = 0.0
        return full


def _strip_noise(strip, block):
    """Noise standard deviation along a strip of padding (the long side is axis 1): plain mean square of the
    differences between neighbours in blocks of `block` pixels along the strip, interpolated."""
    strip = np.asarray(strip, dtype=np.float32).astype(np.float64)
    depth, length = strip.shape
    e = _edges(length, block)
    nb = len(e) - 1
    which = np.repeat(np.arange(nb), np.diff(e))
    dx = (strip[:, 1:] - strip[:, :-1]) ** 2
    ok = which[1:] == which[:-1]
    total = np.bincount(np.broadcast_to(which[:-1][ok], dx[:, ok].shape).ravel(), weights=dx[:, ok].ravel(), minlength=nb)
    count = np.bincount(np.broadcast_to(which[:-1][ok], dx[:, ok].shape).ravel(), minlength=nb).astype(np.float64)
    if depth > 1:
        dy = (strip[1:, :] - strip[:-1, :]) ** 2
        total += np.bincount(np.broadcast_to(which, dy.shape).ravel(), weights=dy.ravel(), minlength=nb)
        count += np.bincount(np.broadcast_to(which, dy.shape).ravel(), minlength=nb)
    sd = np.sqrt(total / np.maximum(count, 1.0) / 2.0)
    centres = np.array([(e[i] + e[i + 1] - 1) / 2.0 for i in range(nb)])
    return _spread(sd, centres, length)


def padding_noise(extended, gap, block):
    """Noise of the padding on the four sides of one padded frame: (top, bottom, left, right), each along its side in
    the coordinates of the padded frame."""
    if gap < 2:
        zero_w, zero_h = np.zeros(extended.shape[1]), np.zeros(extended.shape[0])
        return zero_w, zero_w, zero_h, zero_h
    return (_strip_noise(extended[:gap, :], block), _strip_noise(extended[-gap:, :], block),
            _strip_noise(extended[:, :gap].T, block), _strip_noise(extended[:, -gap:].T, block))


def window_values(crop_imgs, gauss_grid):
    """For every sliding window: i_raw, the height of the Gaussian PSF that best matches the window (it may be
    negative; today's i_hat is this value with the negative ones set to 0), and the centre pixel minus the mean of
    the window. crop_imgs: (frames, windows, pixels of a window). Returns i_raw, centre (both (frames, windows),
    float32) and g_bar (the Gaussian PSF minus its mean, as a window)."""
    crop = np.asarray(crop_imgs, dtype=np.float32)
    pixels = crop.shape[2]
    g_bar = (np.asarray(gauss_grid, dtype=np.float32) - np.float32(np.mean(gauss_grid))).reshape(pixels)
    g_squared_sum = np.float32(np.sum(g_bar * g_bar))
    centred = crop - crop.mean(axis=2, keepdims=True)                 # g_bar sums to 0: the level does not matter
    i_raw = centred @ g_bar / g_squared_sum
    return i_raw, centred[:, :, pixels // 2].copy(), g_bar.reshape(np.asarray(gauss_grid).shape)


def _quantile(values, share):
    """The value below which `share` of the values lie: linear interpolation between the two nearest values in
    sorted order (written out, so that the C++ version can do exactly the same)."""
    n = values.size
    position = share * (n - 1)
    lo = int(np.floor(position))
    hi = min(lo + 1, n - 1)
    part = np.partition(values, [lo, hi])
    return float(part[lo]) + (position - lo) * (float(part[hi]) - float(part[lo]))


def _read_c(z, quiet, window_size, shift):
    """c = minus the value below which QUIET_SHARE of the z of the quiet windows lie, the number of window areas
    these windows cover and their number (c = 1, 0 areas and 0 windows when they are too few)."""
    values = z[quiet & np.isfinite(z)]
    areas = values.size * float(shift * shift) / float(window_size * window_size)
    if areas < QUIET_MIN:
        return 1.0, 0.0, 0
    return -_quantile(values, QUIET_SHARE), areas, int(values.size)


def frame_likelihood(i_raw, centre, g_bar, img, extended, extend, window_size, shift, remove_single=REMOVE_SINGLE):
    """L of every sliding window of one frame. i_raw, centre: (rows of windows, columns of windows); g_bar: the
    Gaussian PSF minus its mean (window_size x window_size); img: the frame; extended: the padded frame as FreeTrace
    cuts the windows from it."""
    height, width = img.shape
    rows, cols = np.arange(0, height, shift), np.arange(0, width, shift)
    half, gap = (window_size - 1) // 2, extend // 2
    n = window_size * window_size
    g_bar = np.asarray(g_bar, dtype=np.float64).reshape(window_size, window_size)
    g_squared_sum = 0.0
    for value in g_bar.ravel():                                                        # one after the other (as in C++)
        g_squared_sum += float(value) * float(value)
    root = np.sqrt(g_squared_sum)
    centre = np.asarray(centre, dtype=np.float64)
    signal = np.asarray(i_raw, dtype=np.float64) * root                                # z x noise sd
    single = (signal > 0) & (centre > SINGLE * signal)
    inside_r = (rows >= half) & (rows <= height - 1 - half)
    inside_c = (cols >= half) & (cols <= width - 1 - half)
    interior = inside_r[:, None] & inside_c[None, :]
    blocks = _BlockNoise(img, window_size)
    top, bottom, left, right = padding_noise(extended, gap, noise_block_size(window_size))

    def z_of(sd_map):
        sd = sd_map[rows][:, cols].copy()
        # a window that reaches into the padding: the larger of the noise of the image and the noise of the padding
        has_noise = sd > 0
        r_top, r_bottom = rows < half, rows > height - 1 - half
        c_left, c_right = cols < half, cols > width - 1 - half
        if r_top.any():
            sd[r_top, :] = np.maximum(sd[r_top, :], top[cols + gap][None, :])
        if r_bottom.any():
            sd[r_bottom, :] = np.maximum(sd[r_bottom, :], bottom[cols + gap][None, :])
        if c_left.any():
            sd[:, c_left] = np.maximum(sd[:, c_left], left[rows + gap][:, None])
        if c_right.any():
            sd[:, c_right] = np.maximum(sd[:, c_right], right[rows + gap][:, None])
        sd[~has_noise] = 0.0                                             # a block of equal pixels stays without noise
        return np.where(sd > 0, signal / np.where(sd > 0, sd, 1.0), 0.0), sd

    sd0 = blocks.sd_map()
    z, sd = z_of(sd0)
    # first reading: every window inside the frame that has noise
    c, areas, count = _read_c(z, interior & (sd > 0), window_size, shift)
    grid_radius = (half + 2 + shift - 1) // shift               # half a window + 2 px, in windows
    for _ in range(ROUNDS):
        level = max(1.0, c)
        flags = z > BRIGHT * level
        notable = z > NOTABLE * level
        core = np.zeros((height, width), dtype=bool)
        core[np.ix_(rows, cols)] = flags & ~single
        z, sd = z_of(blocks.sd_map(exclude=_box_any(core, half, half), fallback=sd0))
        near = _box_any(notable, grid_radius, grid_radius)
        c, areas, count = _read_c(z, interior & ~near & (sd > 0), window_size, shift)
    # c is used when it stands above 1 by AGREE standard deviations of a reading
    used = 1.0
    if areas > 0.0 and c > 1.0 + AGREE * max(QUIET_SD / np.sqrt(areas), QUIET_SD_ONE / np.sqrt(float(count))):
        used = c
    if remove_single:
        strong = single & (z > BRIGHT * max(1.0, c))
        if strong.any():
            # the height of each such pixel above the rest of its window, taken out of every window that contains it
            wr, wc = np.nonzero(strong)
            excess = centre[strong] * (n / (n - 1.0))
            signal = signal.copy()
            for dr in range(-half, half + 1):
                for dc in range(-half, half + 1):
                    pr, pc = rows[wr] + dr, cols[wc] + dc
                    ok = (pr >= 0) & (pr < height) & (pc >= 0) & (pc < width) & (pr % shift == 0) & (pc % shift == 0)
                    if ok.any():
                        np.subtract.at(signal, (pr[ok] // shift, pc[ok] // shift), excess[ok] * (g_bar[half - dr, half - dc] / root))
            z = np.where(sd > 0, signal / np.where(sd > 0, sd, 1.0), 0.0)
    z = z / used
    return (n / 2.0) * np.log1p(np.maximum(z, 0.0) ** 2 / (n * DETECTION_SCALE))


def likelihood_noise(i_raw, centre, g_bar, imgs, extended_imgs, extend, window_size, shift, remove_single=REMOVE_SINGLE):
    """L of every sliding window of every frame, shape (frames, windows, 1), float32 (as likelihood() returns it)."""
    imgs = np.asarray(imgs, dtype=np.float32)
    frames, height, width = imgs.shape
    nr, nc = len(range(0, height, shift)), len(range(0, width, shift))
    out = np.empty((frames, nr * nc, 1), dtype=np.float32)
    for t in range(frames):
        lik = frame_likelihood(np.asarray(i_raw[t]).reshape(nr, nc), np.asarray(centre[t]).reshape(nr, nc), g_bar,
                               imgs[t], extended_imgs[t], extend, window_size, shift, remove_single=remove_single)
        out[t, :, 0] = lik.reshape(-1)
    return out
