from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import random

import pytest

from locality.lmcache_key_boundaries import (
    BOUNDARIES_CONFIG_KEY,
    BOUNDARY_TAG_KEY,
    BoundaryConfigError,
    KeySaltBoundarySchedule,
    MAX_SALT_BYTES,
)


CHUNK_SIZE = 64


def configs(*boundaries: tuple[int, str]) -> dict:
    return {
        BOUNDARIES_CONFIG_KEY: [
            {"offset": offset, "salt": salt} for offset, salt in boundaries
        ],
        "lmcache.ttl": 60,
    }


def test_progressive_boundaries_preserve_public_and_compose_private_scopes() -> None:
    request_configs = configs((256, "org-a"), (384, "user-a"))
    schedule = KeySaltBoundarySchedule.from_request_configs(
        request_configs, chunk_size=CHUNK_SIZE
    )
    resolved = schedule.resolve_chunks(request_configs, range(0, 512, CHUNK_SIZE))

    assert [item and item.get(BOUNDARY_TAG_KEY) for item in resolved[:4]] == [
        None,
        None,
        None,
        None,
    ]
    assert resolved[4][BOUNDARY_TAG_KEY] == resolved[5][BOUNDARY_TAG_KEY]
    assert resolved[6][BOUNDARY_TAG_KEY] == resolved[7][BOUNDARY_TAG_KEY]
    assert resolved[4][BOUNDARY_TAG_KEY] != resolved[6][BOUNDARY_TAG_KEY]
    assert all(BOUNDARIES_CONFIG_KEY not in item for item in resolved if item)


def test_changed_later_salt_keeps_earlier_scope_and_changes_suffix() -> None:
    first = KeySaltBoundarySchedule.from_request_configs(
        configs((256, "org-a"), (384, "user-a")), chunk_size=CHUNK_SIZE
    )
    second = KeySaltBoundarySchedule.from_request_configs(
        configs((256, "org-a"), (384, "user-b")), chunk_size=CHUNK_SIZE
    )

    assert first.tag_for_chunk(320) == second.tag_for_chunk(320)
    assert first.tag_for_chunk(384) != second.tag_for_chunk(384)
    assert first.tag_for_chunk(448) != second.tag_for_chunk(448)


def test_changed_earlier_salt_changes_every_protected_suffix_key() -> None:
    first = KeySaltBoundarySchedule.from_request_configs(
        configs((256, "org-a"), (384, "user-a")), chunk_size=CHUNK_SIZE
    )
    second = KeySaltBoundarySchedule.from_request_configs(
        configs((256, "org-b"), (384, "user-a")), chunk_size=CHUNK_SIZE
    )

    assert first.tag_for_chunk(192) is None
    assert second.tag_for_chunk(192) is None
    for offset in range(256, 512, CHUNK_SIZE):
        assert first.tag_for_chunk(offset) != second.tag_for_chunk(offset)


def test_reserved_tag_cannot_override_derived_identity() -> None:
    request_configs = configs((256, "org-a"))
    request_configs[BOUNDARY_TAG_KEY] = "attacker-controlled"
    with pytest.raises(BoundaryConfigError, match="reserved"):
        KeySaltBoundarySchedule.from_request_configs(
            request_configs, chunk_size=CHUNK_SIZE
        )


@pytest.mark.parametrize(
    "raw,match",
    [
        ("not-a-list", "must be a list"),
        (["not-an-object"], "must be an object"),
        ([{"offset": 0, "salt": "x", "extra": True}], "exactly"),
        ([{"offset": True, "salt": "x"}], "integer"),
        ([{"offset": -64, "salt": "x"}], "non-negative"),
        ([{"offset": 1, "salt": "x"}], "align"),
        ([{"offset": 0, "salt": ""}], "non-empty"),
        ([{"offset": 0, "salt": 3}], "non-empty"),
        (
            [{"offset": 0, "salt": "x"}, {"offset": 0, "salt": "y"}],
            "strictly increasing",
        ),
        (
            [{"offset": 64, "salt": "x"}, {"offset": 0, "salt": "y"}],
            "strictly increasing",
        ),
        ([{"offset": 0, "salt": "x" * (MAX_SALT_BYTES + 1)}], "exceeds"),
    ],
)
def test_malformed_schedules_fail_closed(raw, match: str) -> None:
    with pytest.raises(BoundaryConfigError, match=match):
        KeySaltBoundarySchedule.from_request_configs(
            {BOUNDARIES_CONFIG_KEY: raw}, chunk_size=CHUNK_SIZE
        )


def test_input_configs_are_not_mutated() -> None:
    request_configs = configs((256, "org-a"), (384, "user-a"))
    snapshot = repr(request_configs)
    schedule = KeySaltBoundarySchedule.from_request_configs(
        request_configs, chunk_size=CHUNK_SIZE
    )
    schedule.resolve_chunks(request_configs, range(0, 512, CHUNK_SIZE))
    assert repr(request_configs) == snapshot


def test_digest_is_thread_deterministic() -> None:
    request_configs = configs((256, "org-a"), (384, "user-a"))

    def build() -> tuple[str | None, ...]:
        schedule = KeySaltBoundarySchedule.from_request_configs(
            request_configs, chunk_size=CHUNK_SIZE
        )
        return tuple(schedule.tag_for_chunk(i) for i in range(0, 512, CHUNK_SIZE))

    expected = build()
    with ThreadPoolExecutor(max_workers=32) as executor:
        assert all(result == expected for result in executor.map(lambda _: build(), range(512)))


def test_randomized_prefix_invariants() -> None:
    rng = random.Random(20260715)
    for _ in range(200):
        count = rng.randint(1, 6)
        offsets = sorted(rng.sample(range(0, 16), count))
        boundaries = [(offset * CHUNK_SIZE, f"salt-{rng.getrandbits(128):032x}") for offset in offsets]
        schedule = KeySaltBoundarySchedule.from_request_configs(
            configs(*boundaries), chunk_size=CHUNK_SIZE
        )

        first = offsets[0] * CHUNK_SIZE
        assert all(
            schedule.tag_for_chunk(offset) is None
            for offset in range(0, first, CHUNK_SIZE)
        )
        active = [
            schedule.tag_for_chunk(offset)
            for offset in range(first, 16 * CHUNK_SIZE, CHUNK_SIZE)
        ]
        assert all(tag is not None for tag in active)
