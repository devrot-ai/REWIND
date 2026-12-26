from pathlib import Path
import json

import numpy as np
import pytest

import rewind.rl_selector as selector
from rewind.rl_selector import (
    OBSERVATION_SIZE,
    RunningNormalizer,
    _flatten_observation,
    _cluster_bootstrap_delta,
    _rank_fresh_train_roots,
    _split_supervised_roots,
    _supervised_observation,
    _summarize_policies,
    _transition_time_fields,
)
from rewind.controller import Stage
from rewind.episode_store import feature_vector
from rewind.state import FetchState


def _public_features() -> np.ndarray:
    gripper = np.asarray([1.3, 0.75, 0.8], dtype=np.float32)
    obj = np.asarray([1.2, 0.65, 0.8], dtype=np.float32)
    raw = np.zeros(25, dtype=np.float32)
    raw[0:3] = gripper
    raw[3:6] = obj
    raw[6:9] = obj - gripper
    raw[9:11] = 0.02
    state = FetchState.from_observation(
        {"observation": raw, "achieved_goal": obj, "desired_goal": np.asarray([1.35, 0.8, 0.85])},
        control_period_s=0.04,
    )
    return feature_vector(state)


def test_supervised_selector_root_holdout_never_splits_siblings() -> None:
    root_ids = [f"root-{seed:07d}" for seed in range(2000, 2010)]
    fit_roots, validation_roots = _split_supervised_roots(root_ids)
    fit_again, validation_again = _split_supervised_roots(root_ids)

    assert fit_roots == fit_again and validation_roots == validation_again
    assert not fit_roots & validation_roots
    assert fit_roots | validation_roots == set(root_ids)
    with pytest.raises(selector.SelectorError):
        _split_supervised_roots([root_ids[0]])


def test_supervised_observation_uses_only_current_and_past_state_and_commands() -> None:
    features = _public_features()
    observations = np.stack([features.copy() for _ in range(5)])
    requested_actions = np.full((5, 4), 0.1, dtype=np.float32)
    common = {
        "state_index": 2,
        "controller_stage": next(iter(Stage)).value,
        "verified_lift": True,
        "remaining_steps": 80,
        "maximum_steps": 100,
    }
    first = _supervised_observation(observations, requested_actions, **common)
    future_perturbed_observations = observations.copy()
    future_perturbed_observations[3:] += 1000.0
    future_perturbed_actions = requested_actions.copy()
    future_perturbed_actions[2:] = -0.9
    second = _supervised_observation(future_perturbed_observations, future_perturbed_actions, **common)

    assert _flatten_observation(first).shape == (OBSERVATION_SIZE,)
    assert np.array_equal(first["history_valid_mask"], [0, 0, 0, 0, 0, 1, 1, 1])
    assert first["command_history_valid_mask"].sum() == 2
    assert np.array_equal(first["feasibility"], second["feasibility"])
    assert np.array_equal(_flatten_observation(first), _flatten_observation(second))


def test_fresh_comparison_root_ranking_is_stable_and_excludes_collected_or_reserved(monkeypatch) -> None:
    roots = {
        "root-0003073": "train",
        "root-0003193": "train",
        "root-0003050": "train",
        "root-0004000": "test",
    }
    monkeypatch.setattr(selector, "assign_root_split", lambda root_id: roots[root_id])
    rows = [
        {"root_scene_id": root_id, "seed": int(root_id[-4:]), "split": split}
        for root_id, split in roots.items()
    ]
    first = _rank_fresh_train_roots(
        rows,
        collected_root_ids={"root-0003050"},
        excluded_seeds={3193},
        count=1,
        salt="phase11-regression-fixture-v1",
    )
    second = _rank_fresh_train_roots(
        rows,
        collected_root_ids={"root-0003050"},
        excluded_seeds={3193},
        count=1,
        salt="phase11-regression-fixture-v1",
    )

    assert first == second
    assert first == [{"root_scene_id": "root-0003073", "seed": 3073, "split": "train"}]


def test_running_normalizer_stays_finite_and_uses_only_observations_seen() -> None:
    normalizer = RunningNormalizer(3)
    normalizer.update(np.asarray([1.0, 3.0, 5.0]))
    normalizer.update(np.asarray([3.0, 5.0, 7.0]))

    normalized = normalizer.normalize(np.asarray([2.0, 4.0, 6.0]))

    assert np.isclose(normalizer.count, 2.0001)
    assert np.isfinite(normalized).all()
    assert np.allclose(normalizer.mean, [1.9999, 3.9998, 5.9997], atol=1e-3)


def test_transition_trace_uses_action_source_and_destination_state_indices() -> None:
    first = _transition_time_fields(1, 0.04)
    last = _transition_time_fields(100, 0.04)

    assert first == {
        "state_index": 0,
        "next_state_index": 1,
        "elapsed_seconds": 0.0,
        "next_elapsed_seconds": 0.04,
    }
    assert last == {
        "state_index": 99,
        "next_state_index": 100,
        "elapsed_seconds": 3.96,
        "next_elapsed_seconds": 4.0,
    }


def test_paired_root_bootstrap_and_zero_denominators_are_explicit() -> None:
    baseline = [
        {"root_scene_id": "r1", "condition": "familiar_disturbed", "study_success": False},
        {"root_scene_id": "r2", "condition": "familiar_disturbed", "study_success": True},
    ]
    candidate = [
        {"root_scene_id": "r1", "condition": "familiar_disturbed", "study_success": True},
        {"root_scene_id": "r2", "condition": "familiar_disturbed", "study_success": True},
    ]
    delta = _cluster_bootstrap_delta(candidate, baseline, condition="familiar_disturbed", seed=7, replicates=100)
    rows = [
        {
            "root_scene_id": "r1",
            "condition": "familiar_disturbed",
            "policy": "A_scripted_baseline",
            "study_success": True,
            "technical_failure": False,
            "intervention_count": 0,
            "environment_steps": 100,
            "time_limit_truncated": True,
            "verified_lift": False,
            "repeated_skill_starts": 0,
            "skill_switches": 0,
            "invalid_action_count": 0,
            "skill_start_counts": {},
            "decision_latency_samples": [],
        }
    ]
    summary = _summarize_policies(rows, {"bootstrap_seed": 7, "bootstrap_replicates": 100})

    assert delta["root_count"] == 2
    assert delta["estimate_percentage_points"] == 50.0
    assert summary["A_scripted_baseline"]["rescue_rate_where_A_failed_on_familiar_disturbance"] == {
        "numerator": 0,
        "denominator": 0,
        "rate": None,
    }
