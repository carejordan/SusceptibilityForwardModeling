"""
Python port of suscsim.m — susceptibility-induced field simulation.

`mask`: binary (0/1) or numeric 3-D array, same semantics as MATLAB.
`info`: mapping or object with `MagneticFieldStrength` (Tesla, as in MATLAB DICOM/info).
"""

from __future__ import annotations

from typing import Any, Mapping, Union

import numpy as np


def _field_strength_tesla(info: Union[Mapping[str, Any], Any]) -> float:
    if isinstance(info, Mapping):
        return float(info["MagneticFieldStrength"])
    return float(getattr(info, "MagneticFieldStrength"))


def suscsim(mask: np.ndarray, info: Union[Mapping[str, Any], Any]) -> np.ndarray:
    """
    Scale binary mask by susceptibility difference (water vs air), pad, apply k-space
    dipole kernel, and return field map in Hz (real part; small imaginary noise dropped).
    """
    mask = np.asarray(mask, dtype=np.float64) * 9.41e-6
    b0 = _field_strength_tesla(info) * 10000.0  # Tesla -> Gauss
    gamma = 4258.0  # Hz/Gauss

    dim1, dim2, dim3 = mask.shape

    susc = np.zeros((dim1 * 2, dim2 * 2, dim3 * 2), dtype=np.float64)
    i0, i1 = int(np.floor(dim1 - dim1 / 2)) - 1, int(np.floor(dim1 + dim1 / 2 - 1))
    j0, j1 = int(np.floor(dim2 - dim2 / 2)) - 1, int(np.floor(dim2 + dim2 / 2 - 1))
    k0, k1 = int(np.floor(dim3 - dim3 / 2)) - 1, int(np.floor(dim3 + dim3 / 2 - 1))

    susc[i0:i1, j0:j1, k0:k1] = mask

    sz = susc.shape
    xarr = np.arange(1, sz[0] + 1, dtype=np.float64) - sz[0] / 2.0 - 1.0
    yarr = np.arange(1, sz[1] + 1, dtype=np.float64) - sz[1] / 2.0 - 1.0
    zarr = np.arange(1, sz[2] + 1, dtype=np.float64) - sz[2] / 2.0 - 1.0

    # MATLAB: [x,y,z] = meshgrid(yarr,xarr,zarr) — y first; matches numpy indexing="xy"
    yy, xx, zz = np.meshgrid(yarr, xarr, zarr, indexing="xy")
    zsq = zz * zz
    rsq = xx * xx + yy * yy + zsq

    for axis in range(3):
        susc = np.fft.fftshift(susc, axes=(axis,))
        susc = np.fft.fft(susc, axis=axis)
        susc = np.fft.fftshift(susc, axes=(axis,))

    kratio = np.zeros_like(zsq, dtype=np.float64)
    nz = rsq != 0
    kratio[nz] = zsq[nz] / rsq[nz]
    kratio[~nz] = 1.0

    db = gamma * b0 * (1.0 / 3.0 - kratio) * susc

    del susc
    for axis in range(3):
        db = np.fft.ifftshift(db, axes=(axis,))
        db = np.fft.ifft(db, axis=axis)
        db = np.fft.ifftshift(db, axes=(axis,))

    out = db[i0:i1, j0:j1, k0:k1]
    return np.real(out)
