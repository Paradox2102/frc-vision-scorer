"""Portable normalized template matching for replay's small grayscale crops.

The original archive used OpenCV 5.1 on ARM64. Its FFT operates on float32
but rounds some multiply-adds once, and rounds others twice. Dispatch to IPP
or a different SIMD width changes the correlation *before* normalization.
Keep the original evaluation order explicitly, independent of the host.
Only patch-sized uint8 inputs are used here. Keep all image data local to
the call and cache only transform geometry. The arithmetic follows the
mixed-radix conventions in OpenCV 5.1.0 modules/core/src/dxt.simd.hpp
and the normalization in modules/imgproc/src/templmatch.cpp.
"""

from functools import lru_cache

import cv2
import numpy as np


def _complex(real, imag):
    z = np.empty(real.shape, np.complex64)
    z.real, z.imag = real, imag
    return z


def _multiply_add(a, b, c):
    # Every binary32 product fits exactly in binary64. Only narrow after addition.
    return (a.astype(np.float64) * b + c).astype(np.float32)


def _rotate(x, w, *, fuse_real=False, fuse_imag=True):
    a, b, c, d = x.real, x.imag, w.real, w.imag
    real = _multiply_add(a, c, -(b * d)) if fuse_real else a * c - b * d
    imag = _multiply_add(a, d, b * c) if fuse_imag else a * d + b * c
    return _complex(real, imag)


@lru_cache(maxsize=64)
def _roots(n, radix):
    span = n // radix
    step = np.exp((-2j * np.pi / n) * np.arange(span))
    roots = np.ones((radix, span), np.complex64)
    # Each leg starts from the rounded previous leg, not exp(k * angle).
    for k in range(1, radix):
        roots[k] = roots[k - 1] * step
    return roots


def _four(a, b, c, d):
    total, diff = a + c, a - c
    pair, skew = b + d, 1j * (b - d)
    return total + pair, diff - skew, total - pair, diff + skew


def _butterfly(legs, scalar):
    radix = len(legs)
    a, b = legs[:2]
    if radix == 2:
        return a + b, a - b
    if radix == 3:
        c = legs[2]
        mid = a - 0.5 * (b + c)
        skew = np.complex64(0.8660254037844386j) * (b - c)
        return a + (b + c), mid - skew, mid + skew
    if radix == 4:
        return _four(*legs)
    if radix == 8:
        even = _four(*legs[::2])
        p, q, r, s = _four(*legs[1::2])
        scale = np.float32(2**-0.5)
        odd = p, scale * (q - 1j * q), -1j * r, -scale * (s + 1j * s)
        return [x + sign * y for sign in (1, -1) for x, y in zip(even, odd)]
    if radix != 5:
        raise ValueError("Expected a 2, 3, 5-smooth transform length")
    c, d, e = legs[2:]
    pair1, pair2 = b + e, c + d
    diff1, diff2 = b - e, c - d
    mid = a - 0.25 * (pair1 + pair2)
    offset = np.float32(5**0.5 / 4) * (pair1 - pair2)
    hi, lo = mid + offset, mid - offset
    sin72, sin144 = np.float32(0.9510565162951535), np.float32(0.5877852522924731)
    wide = diff1.astype(np.complex128)
    u = 1j * (sin72 * wide + sin144 * diff2).astype(np.complex64)
    v = 1j * (sin144 * wide - sin72 * diff2).astype(np.complex64)
    dc = a + pair1 + pair2 if scalar else a + (pair1 + pair2)
    return dc, hi - u, lo - v, lo + v, hi + u


def _fft(x):
    """Batched Cooley-Tukey on OpenCV's optimal transform lengths."""
    n = x.shape[-1]
    if n == 1:
        return x
    if n % 5 == 0:
        radix = 5
    elif n % 3 == 0:
        radix = 3
    else:
        radix = 4 if n > 8 else n
    span = n // radix
    parts = _fft(x.reshape(*x.shape[:-1], span, radix).swapaxes(-2, -1))
    if span > 1:
        parts = _rotate(parts, _roots(n, radix), fuse_real=span < 4)
    result = _butterfly(parts.swapaxes(0, -2), scalar=span < 4)
    return np.stack(result).swapaxes(0, -2).reshape(x.shape)


@lru_cache(maxsize=64)
def _pairs(half):
    k = np.arange(1, (half + 1) // 2)
    return k, np.exp((-1j * np.pi / half) * k).astype(np.complex64)


def _split(w, x, inverse=False):
    # The reference real transform processes groups of four, then a scalar tail.
    stop = len(w) // 4 * 4
    values = _rotate(w, x, fuse_real=inverse, fuse_imag=not inverse)
    if stop < len(w):
        values[..., stop:] = _rotate(w[stop:], x[..., stop:], fuse_real=True)
    return values


def _rows(x):
    """Pack even and odd samples together and unfold the real half-spectrum."""
    n = x.shape[-1]
    if n % 2:
        return _fft(x.astype(np.complex64))[..., : n // 2 + 1]
    half = n // 2
    z = _fft(_complex(x[..., ::2], x[..., 1::2]))
    k, w = _pairs(half)
    left, right = z[..., k], z[..., -k].conj()
    even = (left + right) * 0.5
    odd = _split(w, (left - right) * (-0.5j))
    out = np.empty((*x.shape[:-1], half + 1), np.complex64)
    out[..., 0] = z[..., 0].real + z[..., 0].imag
    out[..., half] = z[..., 0].real - z[..., 0].imag
    out[..., k], out[..., half - k] = even + odd, (even - odd).conj()
    if half % 2 == 0:
        out[..., half // 2] = z[..., half // 2].conj()
    return out


def _inverse_rows(x, width):
    """Invert the packed rows, leaving normalization to the final 2D scale."""
    if width % 2:
        full = np.concatenate((x, x[..., :0:-1].conj()), axis=-1)
        return _fft(full.conj()).real
    half = width // 2
    k, w = _pairs(half)
    left, right = x[..., k], x[..., half - k].conj()
    pair = left + right
    delta = 1j * _split(w.conj(), left - right, inverse=True)
    z = np.empty((*x.shape[:-1], half), np.complex64)
    dc, nyquist = x[..., 0].real, x[..., half].real
    z[..., 0] = _complex(dc + nyquist, dc - nyquist)
    z[..., k], z[..., half - k] = pair + delta, (pair - delta).conj()
    if half % 2 == 0:
        z[..., half // 2] = x[..., half // 2].conj() * 2
    return np.ascontiguousarray(_fft(z.conj()).conj()).view(np.float32)


def _correlate(image, template):
    height, width = map(cv2.getOptimalDFTSize, image.shape)
    blocks = np.zeros((2, height, width), np.float32)
    for block, pixels in zip(blocks, (image, template)):
        block[: pixels.shape[0], : pixels.shape[1]] = pixels
    # Do both forward transforms in one batch. Conjugating the second
    # spectrum turns multiplication into correlation rather than convolution.
    a, b = _fft(_rows(blocks).swapaxes(-2, -1))
    product = (a.astype(np.complex128) * b.astype(np.complex128).conj()).astype(
        np.complex64
    )
    # Real DC and Nyquist columns have only one independently stored half.
    count = (height - 1) // 2
    for col in [0, -1] if width % 2 == 0 else [0]:
        product[col, 0] = product[col, 0].real
        if height % 2 == 0:
            product[col, height // 2] = product[col, height // 2].real
        if count:
            product[col, -count:] = product[col, count:0:-1].conj()
    rows = image.shape[0] - template.shape[0] + 1
    cols = image.shape[1] - template.shape[1] + 1
    spectrum = _fft(product.conj()).T[:rows].conj()
    return _inverse_rows(spectrum, width)[:, :cols] * np.float32(1 / (width * height))


def match(image, template):
    """TM_CCOEFF_NORMED for an 8-bit monochrome search and template."""
    if (
        image.ndim != 2
        or template.ndim != 2
        or image.dtype != np.uint8
        or template.dtype != np.uint8
    ):
        raise ValueError("Expected grayscale uint8 pixels")
    h, w = template.shape
    if not h or not w or image.shape[0] < h or image.shape[1] < w:
        raise ValueError("Template must fit in the image")
    mean, std = cv2.meanStdDev(template)
    if not std.item():
        return np.ones((image.shape[0] - h + 1, image.shape[1] - w + 1), np.float32)

    def windows(s):
        return s[h:, w:] - s[:-h, w:] - s[h:, :-w] + s[:-h, :-w]

    sums, squares = cv2.integral2(image, sdepth=cv2.CV_64F)
    total = windows(sums)
    variance = np.maximum(windows(squares) - total * total / template.size, 0)
    denom = std.item() * np.sqrt(template.size) * np.sqrt(variance)
    num = _correlate(image, template) - total * mean.item()
    score = np.divide(num, denom, out=np.zeros_like(num), where=denom > 0)
    # Saturate near-perfect matches, rejecting inconsistent window energy.
    score[np.abs(score) >= 1.125] = 0
    return np.clip(score, -1, 1).astype(np.float32)
