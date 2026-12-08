from dataclasses import replace
import hashlib
from pathlib import Path

import pytest
import torch

from splendor.evaluation import (
    FixedEvaluationConfig, SerializablePolicySpec, read_completed_fixed_summary, run_fixed_evaluation,
)
from test_speed_optimization import _weights, _entry


def _config(tmp_path, *, pipeline_slots=2, chance=False):
    a, b = _weights(tmp_path / 'a.pt', 31), _weights(tmp_path / 'b.pt', 32)
    search = {'simulations': 3, 'determinizations': 1, 'root_noise_fraction': 0., 'seed': 123,
              'fold_forced_phases': True, 'max_simulation_transitions': 128}
    def spec(name, path):
        return SerializablePolicySpec.mcts_checkpoint(name, path, search_config=search,
            search_backend='native_chance' if chance else 'native',
            chance_widening={'k': .25, 'alpha': .5} if chance else None)
    return FixedEvaluationConfig(spec('A', a), spec('B', b), (91, 92),
        policy_seed_base=52, bootstrap_resamples=50, bootstrap_seed=9,
        execution={'backend': 'native_cuda_pool', 'search_workers': 2, 'total_active_games': 3,
            'batch_interface': 'native', 'max_batch_size': 4, 'local_microbatch': 2,
            'shared_slots': 2, 'shared_candidate_width': 128, 'max_batch_wait_ms': 1,
            'pipeline_slots': pipeline_slots, 'inference_mode': 'eager'})


@pytest.mark.parametrize('pipeline_slots,chance', [(1, False), (2, False), (2, True)])
def test_pool_dual_models_match_checked_serial_and_resume(tmp_path, monkeypatch, pipeline_slots, chance):
    torch.set_num_threads(1)
    config = _config(tmp_path, pipeline_slots=pipeline_slots, chance=chance)
    callbacks = []
    pooled = run_fixed_evaluation(config, tmp_path / 'pool.json', pair_callback=callbacks.append)
    reference = run_fixed_evaluation(replace(config, execution=None), tmp_path / 'serial.json')
    assert pooled.summary['passed'] and reference.summary['passed']
    assert len(callbacks) == 2
    stats = pooled.summary['execution_stats']
    assert stats['owner_pipeline_slots'] == pipeline_slots
    assert stats['actual_search_workers'] == 2
    assert stats['actual_active_limit'] == 3
    assert all(not worker['cuda_initialized'] for worker in stats['workers'])
    expected = {hashlib.sha256(Path(spec.checkpoint).read_bytes()).hexdigest()
                for spec in (config.policy_a, config.policy_b)}
    assert set(stats['models']) == expected
    assert all(model['inference']['logical_model_positions'] > 0 for model in stats['models'].values())
    assert stats['inference']['logical_model_positions'] == sum(
        model['inference']['logical_model_positions'] for model in stats['models'].values())
    assert sum(game['simulations'] for game in stats['games']) > 0
    for pair_id in (0, 1):
        actual = sorted(pooled.pair_records[pair_id], key=lambda record: record['game_in_pair'])
        expected = sorted(reference.pair_records[pair_id], key=lambda record: record['game_in_pair'])
        for a, b in zip(actual, expected):
            # Timings vary; game/search outputs must be identical.
            for key in ('policy_seeds', 'first_player', 'game_seed', 'final_state_digest',
                        'status', 'decision_count', 'outcome_for_a', 'scores'):
                assert a[key] == b[key], key
    before = {p.name: p.read_bytes() for p in pooled.game_log_root.glob('pair-*.jsonl')}
    from splendor import multiworker_gpu
    monkeypatch.setattr(multiworker_gpu, 'collect', lambda *a, **kw: pytest.fail('replayed finished games'))
    resumed = run_fixed_evaluation(config, pooled.output_path, resume=True)
    assert resumed.summary['execution_stats'] == stats
    assert before == {p.name: p.read_bytes() for p in pooled.game_log_root.glob('pair-*.jsonl')}


def test_model_batches_do_not_coalesce_across_models():
    from collections import deque
    from splendor.multiworker_gpu import _batch_trigger
    a, b = _entry(0), _entry(1)
    a['event'] = ('batch', (*a['event'][1][:-1], 'model-a'))
    b['event'] = ('batch', (*b['event'][1][:-1], 'model-b'))
    assert _batch_trigger(deque([a, b]), {0, 1}, {}, 4, 64, 0., 1.) is None


def test_completed_panel_reads_no_pair_json_and_retries_damaged_pair(tmp_path, monkeypatch):
    from splendor.evaluation import EvaluationGameStore

    config = FixedEvaluationConfig(
        SerializablePolicySpec.baseline("random"), SerializablePolicySpec.baseline("score"), (91, 92),
    )
    output = tmp_path / "panel.json"
    first = run_fixed_evaluation(config, output, require_scored_pairs=True, record_completion=True)
    assert first.summary["passed"]
    with monkeypatch.context() as patch:
        patch.setattr(EvaluationGameStore, "_read_pair_file",
                      lambda *args: pytest.fail("completed pair JSON was reopened"))
        assert read_completed_fixed_summary(config, output) == first.summary

    kept = first.game_log_root / "pair-0000000.jsonl"
    damaged = first.game_log_root / "pair-0000001.jsonl"
    kept_stamp = kept.stat().st_mtime_ns
    damaged.write_bytes(b"")
    assert read_completed_fixed_summary(config, output) is None
    resumed = run_fixed_evaluation(config, output, resume=True, require_scored_pairs=True,
                                   record_completion=True)
    assert resumed.summary["passed"] and read_completed_fixed_summary(config, output) == resumed.summary
    assert kept.stat().st_mtime_ns == kept_stamp


def test_pool_configuration_rejects_ignored_inference_and_non_native(tmp_path):
    config = _config(tmp_path)
    with pytest.raises(ValueError, match='conflicts'):
        replace(config, policy_a=replace(config.policy_a, inference={'actor_projection': True}))
    with pytest.raises(ValueError, match='native MCTS or greedy'):
        replace(config, policy_a=SerializablePolicySpec.baseline('random'))


@pytest.mark.parametrize('greedy_side', ['a', 'b', 'both'])
def test_pool_greedy_matches_serial_argmax_and_has_zero_search(tmp_path, greedy_side):
    torch.set_num_threads(1)
    config = _config(tmp_path, pipeline_slots=1)
    search = {**config.policy_a.search_config, 'simulations': 8, 'determinizations': 4}
    a = replace(config.policy_a, search_config=search)
    b = replace(config.policy_b, search_config=search)
    if greedy_side in ('a', 'both'):
        a = SerializablePolicySpec.greedy_checkpoint('A', a.checkpoint)
    if greedy_side in ('b', 'both'):
        b = SerializablePolicySpec.greedy_checkpoint('B', b.checkpoint)
    config = replace(config, policy_a=a, policy_b=b)
    pooled = run_fixed_evaluation(config, tmp_path/'pool.json')
    reference = run_fixed_evaluation(replace(config, execution=None), tmp_path/'serial.json')
    assert pooled.summary['passed'] and reference.summary['passed']
    for pair_id in (0, 1):
        actual = sorted(pooled.pair_records[pair_id], key=lambda r:r['game_in_pair'])
        expected = sorted(reference.pair_records[pair_id], key=lambda r:r['game_in_pair'])
        for observed, original in zip(actual, expected, strict=True):
            for field in ('policy_seeds','first_player','game_seed','final_state_digest',
                          'status','decision_count','outcome_for_a','scores'):
                assert observed[field] == original[field], field
            for side, spec in (('a', a), ('b', b)):
                stats = observed[f'policy_{side}_stats']
                if spec.kind == 'greedy_checkpoint':
                    assert stats['simulations'] == stats['determinizations'] == stats['state_transitions'] == 0
                    assert stats['searchable_decisions'] == 0
                else:
                    assert stats['simulations'] == 8*stats['searchable_decisions']
                    assert stats['determinizations'] == 4*stats['searchable_decisions']


def test_pool_checked_watchdog_is_not_scored(tmp_path):
    config = replace(_config(tmp_path), game_seeds=(91,), max_completed_turns=1)
    result = run_fixed_evaluation(config, tmp_path / 'truncated.json')
    assert not result.summary['passed']
    assert result.summary['completed_games'] == 2
    assert all(record['outcome_for_a'] is None for record in result.pair_records[0])


def test_pool_interrupt_keeps_finished_games_and_resumes(tmp_path):
    config = _config(tmp_path)
    output = tmp_path / 'interrupted.json'
    def stop(_result):
        raise KeyboardInterrupt
    with pytest.raises(KeyboardInterrupt):
        run_fixed_evaluation(config, output, pair_callback=stop)
    import json
    partial = json.loads(output.read_text())
    assert partial['completed_pairs'] >= 1
    result = run_fixed_evaluation(config, output, resume=True, require_scored_pairs=True)
    assert result.summary['passed'] and result.summary['completed_pairs'] == 2
    assert all(len(records) == 2 for records in result.pair_records.values())


def test_summary_checkpoints_update_incrementally_without_rescanning_directory(tmp_path, monkeypatch):
    from splendor.evaluation import EvaluationGameStore
    torch.set_num_threads(1)
    config = _config(tmp_path, pipeline_slots=1)
    config = replace(
        config,
        policy_a=SerializablePolicySpec.greedy_checkpoint('A', config.policy_a.checkpoint),
        policy_b=SerializablePolicySpec.greedy_checkpoint('B', config.policy_b.checkpoint),
        game_seeds=(91, 92, 93),
    )
    full_scans = []
    original_games = EvaluationGameStore.games

    def counted_games(self, index=0, block=0):
        key = (-1, -1) if self.flat else (index, block)
        if key not in self._cache:
            full_scans.append(len(full_scans))
        return original_games(self, index, block)

    monkeypatch.setattr(EvaluationGameStore, 'games', counted_games)
    result = run_fixed_evaluation(config, tmp_path / 'inc.json', summary_every=1)
    assert result.summary['passed'] and result.summary['completed_pairs'] == 3
    # Only startup checks (2) + final authoritative pass (1), never per-checkpoint scans.
    assert len(full_scans) <= 3


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')
def test_pool_greedy_cuda_compiled_matches_cpu_serial(tmp_path):
    from splendor.entity_attention import EntityAttention, EntityAttentionConfig
    from splendor.features import FEATURE_SCHEMA_VERSION
    from splendor.ppo import TRAINING_CHECKPOINT_FORMAT_VERSION
    from splendor.replay import RULESET_ID
    from dataclasses import asdict

    torch.set_num_threads(1)
    paths = []
    for name, seed in (('a.pt', 41), ('b.pt', 42)):
        torch.manual_seed(seed)
        model = EntityAttention(EntityAttentionConfig(
            hidden=32, heads=2, layers=1, ffn_hidden=64,
            market_relations=True, value_readout='global_players_market'))
        path = tmp_path / name
        torch.save({
            'format_version': TRAINING_CHECKPOINT_FORMAT_VERSION,
            'feature_schema_version': FEATURE_SCHEMA_VERSION,
            'metadata': {'rules_version': RULESET_ID},
            'model_config': asdict(model.config),
            'model_state_dict': model.state_dict(),
        }, path)
        paths.append(path)
    a, b = paths
    config = FixedEvaluationConfig(
        SerializablePolicySpec.greedy_checkpoint('A', a),
        SerializablePolicySpec.greedy_checkpoint('B', b),
        (91,),
        policy_seed_base=52,
        bootstrap_resamples=10,
        bootstrap_seed=9,
        device='cuda',
        execution={
            'backend': 'native_cuda_pool', 'search_workers': 2, 'total_active_games': 2,
            'batch_interface': 'native', 'max_batch_size': 16, 'local_microbatch': 8,
            'shared_slots': 2, 'shared_candidate_width': 256, 'max_batch_wait_ms': 1,
            'pipeline_slots': 2, 'inference_mode': 'compiled', 'compile_mode': 'native-cudagraph',
            'batch_buckets': [8, 16], 'candidate_buckets': [32, 48, 64],
            'compile_failure_policy': 'fail_fast', 'native_transport': 'reused',
        },
    )
    pooled = run_fixed_evaluation(config, tmp_path / 'cuda_greedy.json')
    serial = run_fixed_evaluation(replace(config, device='cpu', execution=None), tmp_path / 'cpu_greedy.json')
    assert pooled.summary['passed'] and serial.summary['passed']
    actual = sorted(pooled.pair_records[0], key=lambda r: r['game_in_pair'])
    expected = sorted(serial.pair_records[0], key=lambda r: r['game_in_pair'])
    for row_a, row_b in zip(actual, expected, strict=True):
        assert row_a['final_state_digest'] == row_b['final_state_digest']
        assert row_a['outcome_for_a'] == row_b['outcome_for_a']
        assert row_a['policy_a_stats']['simulations'] == 0
        assert row_a['policy_b_stats']['simulations'] == 0
