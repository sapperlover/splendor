from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from splendor.actions import (
    BuyMarket,
    BuyReserved,
    ClaimNoble,
    Pay,
    ReserveDeck,
    ReserveMarket,
    ReturnTokens,
    TakeDistinct,
    TakePair,
)
from splendor.compact_candidates import (
    CANONICAL_CANDIDATE_LUT,
    canonical_candidate_lut,
    decode_compact_candidates,
    dense_candidate_nbytes,
    encode_compact_candidates,
    max_compact_candidate_nbytes,
)
from splendor.contracts import (
    DecisionRequest,
    PendingObservation,
    PublicReservedCard,
)
from splendor.features import FEATURE_SCHEMA, encode_decision
from splendor.model import Color, DecisionPhase, ReservationSource, Tier, TokenVector
from splendor.observation import build_observation
from splendor.search_inference import NativePackedTransfer


def _phase_candidate_rows(initial_state, catalog) -> np.ndarray:
    base = build_observation(initial_state, 0, catalog)
    reserved_card = base.market.tier_one[0]
    known_reservation = PublicReservedCard(
        reserved_card.tier,
        ReservationSource.MARKET,
        reserved_card,
    )
    main_observation = replace(
        base,
        self_public=replace(base.self_public, reserved_cards=(known_reservation,)),
    )
    main_actions = (
        TakeDistinct((Color.WHITE, Color.BLUE, Color.GREEN)),
        TakePair(Color.RED),
        ReserveMarket(base.market.tier_two[0].card_id),
        ReserveDeck(Tier.THREE),
        BuyMarket(base.market.tier_three[0].card_id),
        BuyReserved(reserved_card.card_id),
    )
    cases = [(main_observation, action) for action in main_actions]

    payment_target = base.market.tier_two[0]
    cases.append(
        (
            replace(
                base,
                phase=DecisionPhase.PAYMENT,
                pending=PendingObservation(
                    BuyMarket(payment_target.card_id),
                    payment_target=payment_target,
                ),
            ),
            Pay(TokenVector(white=1, gold=1)),
        )
    )
    cases.append(
        (
            replace(
                base,
                phase=DecisionPhase.RETURN_TOKENS,
                pending=PendingObservation(
                    TakeDistinct((Color.WHITE, Color.BLUE, Color.GREEN)),
                    tokens_to_return=2,
                ),
            ),
            ReturnTokens(TokenVector(blue=1, gold=1)),
        )
    )
    noble = base.nobles_in_play[0]
    cases.append(
        (
            replace(
                base,
                phase=DecisionPhase.CHOOSE_NOBLE,
                pending=PendingObservation(
                    TakeDistinct((Color.WHITE, Color.BLUE, Color.GREEN)),
                    eligible_nobles=(noble,),
                ),
            ),
            ClaimNoble(noble.noble_id),
        )
    )
    return np.stack(
        [
            encode_decision(DecisionRequest(observation, (action,))).candidate_features[0]
            for observation, action in cases
        ]
    )


def _dense_batch(rows: np.ndarray, width: int, counts: list[int]) -> tuple[np.ndarray, np.ndarray]:
    features = np.zeros((len(counts), width, FEATURE_SCHEMA.action_dim), dtype=np.float32)
    mask = np.zeros((len(counts), width), dtype=np.bool_)
    for row, count in enumerate(counts):
        features[row, :count] = rows[np.arange(count) % len(rows)]
        mask[row, :count] = True
    return features, mask


def _bits(array: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(array).view(np.uint32)


@pytest.mark.parametrize("width,padded_rows", [(32, 7), (48, 9)])
def test_all_phases_c32_c48_and_tail_b_padding(
    initial_state, catalog, width: int, padded_rows: int
) -> None:
    candidate_rows = _phase_candidate_rows(initial_state, catalog)
    actual_rows = 4
    counts = [0, 3, width // 2, width]
    dense, dense_mask = _dense_batch(candidate_rows, width, counts)

    source_row_stride = width * FEATURE_SCHEMA.action_dim + 11
    source_storage = np.zeros((actual_rows, source_row_stride), dtype=np.float32)
    source = np.lib.stride_tricks.as_strided(
        source_storage,
        shape=(actual_rows, width, FEATURE_SCHEMA.action_dim),
        strides=(source_row_stride * 4, FEATURE_SCHEMA.action_dim * 4, 4),
    )
    source[...] = dense
    compact = encode_compact_candidates(source, dense_mask)

    assert compact.stats.compact_bytes < compact.stats.dense_candidate_bytes
    destination = torch.full(
        (padded_rows, width, FEATURE_SCHEMA.action_dim), -99.0, dtype=torch.float32
    )
    destination_mask = torch.ones((padded_rows, width), dtype=torch.uint8)
    pointer = destination.data_ptr()
    mask_pointer = destination_mask.data_ptr()
    decode_compact_candidates(compact, destination, destination_mask)

    assert destination.data_ptr() == pointer
    assert destination_mask.data_ptr() == mask_pointer
    decoded = destination.numpy()
    decoded_mask = destination_mask.numpy()
    assert np.array_equal(_bits(decoded[:actual_rows]), _bits(dense))
    assert np.array_equal(decoded_mask[:actual_rows], dense_mask)
    assert not decoded[actual_rows:].any()
    assert not decoded_mask[actual_rows:].any()


def test_every_static_lut_code_round_trips_bit_exactly() -> None:
    rows = [
        (column, code, value)
        for column in range(FEATURE_SCHEMA.action_dim)
        for code, value in enumerate(CANONICAL_CANDIDATE_LUT[column])
        if code == 0 or np.any(CANONICAL_CANDIDATE_LUT[column, :code] != value)
    ]
    dense = np.zeros((len(rows), 1, FEATURE_SCHEMA.action_dim), dtype=np.float32)
    for row, (column, _code, value) in enumerate(rows):
        dense[row, 0, column] = value
    mask = np.ones((len(rows), 1), dtype=np.bool_)
    compact = encode_compact_candidates(dense, mask)
    destination = torch.empty_like(torch.from_numpy(dense))
    decode_compact_candidates(compact, destination)
    assert np.array_equal(_bits(destination.numpy()), _bits(dense))


def test_noncanonical_values_and_nonprefix_masks_are_rejected() -> None:
    features = np.zeros((1, 4, FEATURE_SCHEMA.action_dim), dtype=np.float32)
    features[0, :3, 0] = 1.0
    mask = np.zeros((1, 4), dtype=np.bool_)
    mask[0, :3] = True
    encode_compact_candidates(features, mask)

    noncanonical = features.copy()
    noncanonical[0, 0, 0] = np.float32(0.75)
    with pytest.raises(ValueError, match="noncanonical candidate feature"):
        encode_compact_candidates(noncanonical, mask)

    nonprefix = mask.copy()
    nonprefix[0, 3] = True
    nonprefix[0, 2] = False
    with pytest.raises(ValueError, match="valid prefix"):
        encode_compact_candidates(features, nonprefix)


def test_cpu_bytes_and_reusable_output(initial_state, catalog) -> None:
    rows = np.repeat(_phase_candidate_rows(initial_state, catalog), 2, axis=0)
    width = 64
    counts = [5, 11, 19, 27, 33, 41, 57, 64]
    dense, mask = _dense_batch(rows, width, counts)
    capacity = max_compact_candidate_nbytes(len(counts), width)
    out = torch.empty(capacity, dtype=torch.uint8)
    compact = encode_compact_candidates(dense, mask, out=out)
    stats = compact.stats

    assert compact.storage is out
    assert compact.nbytes <= capacity
    assert stats.rows == len(counts)
    assert stats.width == width
    assert stats.valid_candidates == sum(counts)
    assert stats.compact_bytes == compact.nbytes == compact.data.numel()
    assert stats.dense_candidate_bytes == dense_candidate_nbytes(len(counts), width)
    assert stats.bytes_saved > 0

    destination = torch.empty_like(torch.from_numpy(dense))
    destination_mask = torch.empty_like(torch.from_numpy(mask))
    decode_compact_candidates(compact, destination, destination_mask)
    assert np.array_equal(_bits(destination.numpy()), _bits(dense))
    assert np.array_equal(destination_mask.numpy(), mask)


def test_native_leaf_cache_compaction_then_compact_transport_cpu() -> None:
    native = pytest.importorskip("splendor._native_search")
    from splendor.benchmark_search import fixed_requests
    from splendor.mcts_policy import MCTSConfig
    from splendor.native_policy import _default_catalog

    catalog = native.Catalog(_default_catalog())
    width = 48
    capacity = 4
    requests = [fixed_requests()[0][1], fixed_requests()[0][1], fixed_requests()[1][1]]
    probe = native.NativeBatch(catalog, False, capacity, width)
    float_stride, mask_stride = probe.float_stride(), probe.mask_stride()
    floats = np.zeros((capacity, float_stride), dtype=np.float32)
    masks = np.zeros((capacity, mask_stride), dtype=np.bool_)
    batch = native.NativeBatch(
        catalog, False, capacity, width, floats.reshape(-1), masks.reshape(-1)
    )
    config = MCTSConfig(simulations=2, determinizations=1, root_noise_fraction=0.0)
    for index, request in enumerate(requests):
        job = native.SearchJob(catalog, request, config, 0, 500 + index, False, 0.0)
        assert batch.fill(job) == 1

    layout = batch.packed()
    base_float, candidate_elements = next(
        (offset, count) for name, offset, count, _ in layout["float_fields"]
        if name == "candidate_features"
    )
    base_mask = next(
        offset for name, offset, _, _ in layout["mask_fields"] if name == "candidate_mask"
    )
    action_dim = candidate_elements // width
    row_widths = np.zeros(len(requests), dtype=np.int32)
    for row in range(len(requests)):
        row_widths[row] = int(np.asarray(masks[row, base_mask:base_mask + width]).sum())
    cache = native.NativeLeafCache(8)
    prepared = cache.prepare(
        floats.reshape(-1), masks.reshape(-1), row_widths, len(requests),
        float_stride, mask_stride, base_float, base_mask, action_dim, width + 1,
        "compact-cache-cpu",
    )
    physical_rows = int(prepared["miss_rows"])
    assert 0 < physical_rows <= len(requests)

    candidate_source = np.asarray(
        np.lib.stride_tricks.as_strided(
            floats[:, base_float:base_float + candidate_elements],
            shape=(physical_rows, width, action_dim),
            strides=(float_stride * 4, action_dim * 4, 4),
            writeable=False,
        )
    )
    mask_source = masks[:physical_rows, base_mask:base_mask + width]
    compact = encode_compact_candidates(candidate_source, mask_source)
    destination = torch.empty(
        (physical_rows + 2, width, action_dim), dtype=torch.float32
    )
    destination_mask = torch.zeros((physical_rows + 2, width), dtype=torch.bool)
    decode_compact_candidates(compact, destination, destination_mask)
    assert np.array_equal(
        _bits(destination[:physical_rows].numpy()), _bits(candidate_source)
    )
    assert not destination[physical_rows:].any()


@pytest.mark.parametrize("width,padded_rows", [(32, 6), (48, 6)])
def test_native_packed_transfer_compact_staging_cpu(
    initial_state, catalog, width: int, padded_rows: int
) -> None:
    candidate_rows = _phase_candidate_rows(initial_state, catalog)
    actual_rows = 4
    capacity = 6
    counts = [1, 5, width // 2, width]
    dense, dense_mask = _dense_batch(candidate_rows, width, counts)
    state_float_count = 11
    state_mask_count = 5
    float_stride = state_float_count + width * FEATURE_SCHEMA.action_dim
    mask_stride = state_mask_count + width

    float_host = np.arange(capacity * float_stride, dtype=np.float32).reshape(
        capacity, float_stride
    )
    mask_host = np.zeros((capacity, mask_stride), dtype=np.bool_)
    mask_host[:, :state_mask_count] = True
    float_host[:actual_rows, state_float_count:] = dense.reshape(
        actual_rows, width * FEATURE_SCHEMA.action_dim
    )
    mask_host[:actual_rows, state_mask_count:] = dense_mask

    transfer = object.__new__(NativePackedTransfer)
    transfer.state_only = False
    transfer.capacity = capacity
    transfer.width = width
    transfer.float_stride = float_stride
    transfer.mask_stride = mask_stride
    transfer.float_host = torch.from_numpy(float_host)
    transfer.mask_host = torch.from_numpy(mask_host)
    transfer.float_staging = transfer.float_host.numpy().reshape(-1)
    transfer.mask_staging = transfer.mask_host.numpy().reshape(-1)
    transfer.float_dev = torch.full(
        (capacity * float_stride,), -99.0, dtype=torch.float32
    )
    transfer.mask_dev = torch.ones(capacity * mask_stride, dtype=torch.bool)
    transfer.evaluator = SimpleNamespace(
        compiled=SimpleNamespace(batch_for=lambda rows: padded_rows), device="cpu"
    )
    transfer._compact_candidates = True
    transfer._compact_float_offset = state_float_count
    transfer._compact_mask_offset = state_mask_count
    compact_capacity = max_compact_candidate_nbytes(capacity, width)
    transfer._compact_host = torch.empty(compact_capacity, dtype=torch.uint8)
    transfer._compact_dev = torch.empty(compact_capacity, dtype=torch.uint8)
    transfer._compact_lut = canonical_candidate_lut("cpu")
    transfer._compact_counters = {
        "batches": 0, "logical_rows": 0, "padded_rows": 0,
        "valid_candidates": 0, "candidate_h2d_bytes": 0,
        "dense_candidate_h2d_bytes": 0,
    }

    transfer._stage_inputs_compact(actual_rows)
    device_float = transfer.float_dev.view(capacity, float_stride).numpy()
    device_mask = transfer.mask_dev.view(capacity, mask_stride).numpy()
    assert np.array_equal(
        device_float[:padded_rows, :state_float_count],
        float_host[:padded_rows, :state_float_count],
    )
    assert np.array_equal(
        device_mask[:padded_rows, :state_mask_count],
        mask_host[:padded_rows, :state_mask_count],
    )
    assert np.array_equal(
        _bits(device_float[:actual_rows, state_float_count:]),
        _bits(dense.reshape(actual_rows, width * FEATURE_SCHEMA.action_dim)),
    )
    assert np.array_equal(
        device_mask[:actual_rows, state_mask_count:], dense_mask
    )
    assert not device_float[actual_rows:padded_rows, state_float_count:].any()
    assert not device_mask[actual_rows:padded_rows, state_mask_count:].any()
    assert transfer._compact_counters["batches"] == 1
    assert transfer._compact_counters["logical_rows"] == actual_rows
    assert transfer._compact_counters["padded_rows"] == padded_rows
    assert transfer._compact_counters["valid_candidates"] == sum(counts)
    assert (
        transfer._compact_counters["candidate_h2d_bytes"]
        < transfer._compact_counters["dense_candidate_h2d_bytes"]
    )
    stats = transfer.compact_candidate_stats()
    assert stats is not None and stats["bytes_saved"] > 0


def test_cuda_fixed_address_round_trip_when_available(initial_state, catalog) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available in this environment")

    candidate_rows = _phase_candidate_rows(initial_state, catalog)
    width = 48
    counts = [1, 7, 31, 48]
    dense, mask = _dense_batch(candidate_rows, width, counts)
    compact = encode_compact_candidates(dense, mask, pin_memory=True)
    device_compact = compact.to("cuda", non_blocking=True)

    row_stride = width * FEATURE_SCHEMA.action_dim + 5
    destination_storage = torch.empty(
        (6 * row_stride,), dtype=torch.float32, device="cuda"
    )
    destination_mask_storage = torch.empty(
        (6 * (width + 3),), dtype=torch.uint8, device="cuda"
    )
    destination = torch.as_strided(
        destination_storage,
        (6, width, FEATURE_SCHEMA.action_dim),
        (row_stride, FEATURE_SCHEMA.action_dim, 1),
    )
    destination_mask = torch.as_strided(
        destination_mask_storage,
        (6, width),
        (width + 3, 1),
    )
    pointer = destination_storage.data_ptr()
    mask_pointer = destination_mask_storage.data_ptr()
    decode_compact_candidates(device_compact, destination, destination_mask)
    torch.cuda.synchronize()

    assert destination_storage.data_ptr() == pointer
    assert destination_mask_storage.data_ptr() == mask_pointer
    assert torch.equal(destination[: len(counts)].cpu(), torch.from_numpy(dense))
    assert torch.equal(destination_mask[: len(counts)].cpu(), torch.from_numpy(mask))
    assert not destination[len(counts):].any()
    assert not destination_mask[len(counts):].any()
