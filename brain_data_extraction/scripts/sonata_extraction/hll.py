"""Dependency-free HyperLogLog (64-bit) for per-pathway directed-pair cardinality.

Precision ``p`` controls accuracy vs memory: ``m = 2**p`` registers (uint8 each).
Default ``p=12`` => 4096 bytes per sketch (~1 MB for 256 pathways).
"""
from __future__ import annotations

import math
from typing import Any

# Version string written to extraction_coverage.json
HLL_IMPLEMENTATION_VERSION = "hll64_morton_v1"

# Default precision (research-grade balance; ~1–2% typical error at large n)
DEFAULT_PRECISION = 12


def pack_pair(src: int, tgt: int) -> int:
    """Pack directed (src, tgt) into uint64. Node ids < 2**19 (~524k) for O1 S1."""
    if src < 0 or tgt < 0:
        raise ValueError("negative node id")
    if src >= (1 << 19) or tgt >= (1 << 19):
        raise ValueError(f"node id out of range for pack shift=19: src={src}, tgt={tgt}")
    return (src << 19) | tgt


def mix64(x: int) -> int:
    """SplitMix64: 64-bit avalanche (deterministic, fast)."""
    x &= (1 << 64) - 1
    x = (x + 0x9E3779B97F4A7C15) & ((1 << 64) - 1)
    z = x
    z ^= (z >> 30) & ((1 << 64) - 1)
    z = (z * 0xBF58476D1CE4E5B9) & ((1 << 64) - 1)
    z ^= (z >> 27) & ((1 << 64) - 1)
    z = (z * 0x94D049BB133111EB) & ((1 << 64) - 1)
    z ^= (z >> 31) & ((1 << 64) - 1)
    return z


class HyperLogLog:
    """Standard HyperLogLog on 64-bit hashes (add pre-mixed keys via ``add_hash``)."""

    __slots__ = ("p", "m", "M")

    def __init__(self, precision: int = DEFAULT_PRECISION) -> None:
        if not (4 <= precision <= 18):
            raise ValueError("precision must be in [4, 18]")
        self.p = precision
        self.m = 1 << precision
        self.M = bytearray(self.m)

    def add_hash(self, h: int) -> None:
        h &= (1 << 64) - 1
        p = self.p
        m = self.m
        j = h >> (64 - p)
        tail = h & ((1 << (64 - p)) - 1)
        wbits = 64 - p
        if tail == 0:
            rho = wbits + 1
        else:
            rho = wbits - tail.bit_length() + 1
        if rho > 255:
            rho = 255
        if rho > self.M[j]:
            self.M[j] = rho

    def add_packed_pair(self, packed: int) -> None:
        self.add_hash(mix64(packed))

    def cardinality(self) -> float:
        """Cardinality estimate (standard HLL small-range correction when many empty registers)."""
        m = self.m
        p = self.p
        M = self.M
        alpha = self._alpha()
        z = 0.0
        v = 0
        for j in range(m):
            mj = M[j]
            z += 2.0 ** (-mj)
            if mj == 0:
                v += 1
        if z <= 0:
            return 0.0
        e = alpha * m * m / z
        if e <= 2.5 * m and v > 0:
            return m * math.log(m / v)
        return e

    def _alpha(self) -> float:
        m = float(self.m)
        return 0.7213 / (1.0 + 1.079 / m)

    def merge_metadata(self) -> dict[str, Any]:
        return {
            "hll_precision": self.p,
            "hll_registers": self.m,
            "hll_version": HLL_IMPLEMENTATION_VERSION,
        }
