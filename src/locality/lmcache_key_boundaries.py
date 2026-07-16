"""Progressive, chunk-aligned isolation for LMCache request configs.

LMCache folds ``lmcache.tag.*`` request configs into ``CacheEngineKey``.
This module turns an ordered set of token-offset boundaries into a cumulative,
domain-separated tag.  Chunks before the first boundary remain shareable;
chunks at and after a boundary are isolated by every boundary seen so far.

The implementation is dependency-free so its key semantics can be tested and
benchmarked without a GPU or a running LMCache deployment.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from typing import Any, Iterable, Mapping


BOUNDARIES_CONFIG_KEY = "lmcache.key_salt_boundaries"
BOUNDARY_TAG_KEY = "lmcache.tag.key_salt_boundary"
SCHEMA = b"lmcache-key-salt-boundaries-v1\x00"
MAX_SALT_BYTES = 4096


class BoundaryConfigError(ValueError):
    """Raised before lookup/store when a boundary schedule is ambiguous."""


@dataclass(frozen=True, slots=True)
class KeySaltBoundary:
    """Activate ``salt`` at the LMCache chunk beginning at ``offset``."""

    offset: int
    salt: str


def _next_digest(previous: bytes, boundary: KeySaltBoundary) -> bytes:
    salt = boundary.salt.encode("utf-8")
    payload = (
        SCHEMA
        + previous
        + boundary.offset.to_bytes(8, "big", signed=False)
        + len(salt).to_bytes(4, "big", signed=False)
        + salt
    )
    return hashlib.sha256(payload).digest()


@dataclass(frozen=True, slots=True)
class KeySaltBoundarySchedule:
    """Validated schedule with precomputed cumulative boundary digests."""

    boundaries: tuple[KeySaltBoundary, ...]
    digests: tuple[str, ...]
    chunk_size: int

    @classmethod
    def from_request_configs(
        cls,
        request_configs: Mapping[str, Any] | None,
        *,
        chunk_size: int,
    ) -> "KeySaltBoundarySchedule":
        if isinstance(chunk_size, bool) or not isinstance(chunk_size, int):
            raise BoundaryConfigError("chunk_size must be an integer")
        if chunk_size <= 0:
            raise BoundaryConfigError("chunk_size must be positive")

        if not request_configs or BOUNDARIES_CONFIG_KEY not in request_configs:
            return cls((), (), chunk_size)
        if BOUNDARY_TAG_KEY in request_configs:
            raise BoundaryConfigError(
                f"{BOUNDARY_TAG_KEY} is reserved and cannot be supplied directly"
            )

        raw = request_configs[BOUNDARIES_CONFIG_KEY]
        if not isinstance(raw, list):
            raise BoundaryConfigError(f"{BOUNDARIES_CONFIG_KEY} must be a list")

        boundaries: list[KeySaltBoundary] = []
        previous_offset = -1
        digest = bytes(32)
        digests: list[str] = []
        for index, item in enumerate(raw):
            if not isinstance(item, Mapping):
                raise BoundaryConfigError(f"boundary {index} must be an object")
            if set(item) != {"offset", "salt"}:
                raise BoundaryConfigError(
                    f"boundary {index} must contain exactly 'offset' and 'salt'"
                )

            offset = item["offset"]
            salt = item["salt"]
            if isinstance(offset, bool) or not isinstance(offset, int):
                raise BoundaryConfigError(f"boundary {index} offset must be an integer")
            if offset < 0:
                raise BoundaryConfigError(f"boundary {index} offset must be non-negative")
            if offset % chunk_size:
                raise BoundaryConfigError(
                    f"boundary {index} offset must align to chunk_size={chunk_size}"
                )
            if offset <= previous_offset:
                raise BoundaryConfigError("boundary offsets must be strictly increasing")
            if not isinstance(salt, str) or not salt:
                raise BoundaryConfigError(f"boundary {index} salt must be non-empty")
            salt_bytes = salt.encode("utf-8")
            if len(salt_bytes) > MAX_SALT_BYTES:
                raise BoundaryConfigError(
                    f"boundary {index} salt exceeds {MAX_SALT_BYTES} UTF-8 bytes"
                )

            boundary = KeySaltBoundary(offset=offset, salt=salt)
            boundaries.append(boundary)
            digest = _next_digest(digest, boundary)
            digests.append(digest.hex())
            previous_offset = offset

        return cls(tuple(boundaries), tuple(digests), chunk_size)

    def tag_for_chunk(self, start_offset: int) -> str | None:
        """Return the cumulative tag active for a chunk start offset."""

        if isinstance(start_offset, bool) or not isinstance(start_offset, int):
            raise BoundaryConfigError("chunk start offset must be an integer")
        if start_offset < 0 or start_offset % self.chunk_size:
            raise BoundaryConfigError(
                f"chunk start offset must be non-negative and align to {self.chunk_size}"
            )
        active: str | None = None
        for boundary, digest in zip(self.boundaries, self.digests, strict=True):
            if boundary.offset > start_offset:
                break
            active = digest
        return active

    def configs_for_chunk(
        self,
        request_configs: Mapping[str, Any] | None,
        start_offset: int,
    ) -> dict[str, Any] | None:
        """Return key configs for one chunk without mutating caller input."""

        if not request_configs:
            return None
        resolved = dict(request_configs)
        resolved.pop(BOUNDARIES_CONFIG_KEY, None)
        tag = self.tag_for_chunk(start_offset)
        if tag is not None:
            resolved[BOUNDARY_TAG_KEY] = tag
        return resolved or None

    def resolve_chunks(
        self,
        request_configs: Mapping[str, Any] | None,
        starts: Iterable[int],
    ) -> list[dict[str, Any] | None]:
        """Resolve configs for an ordered collection of chunk starts."""

        return [self.configs_for_chunk(request_configs, start) for start in starts]
