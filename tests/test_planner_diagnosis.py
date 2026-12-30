from __future__ import annotations

import numpy as np

from rewind.config import load_config
from rewind.control_config import load_controller_config
from rewind.controller import ScriptedFetchController
from rewind.disturbance import DisturbanceEvent, DisturbanceExecutor
from rewind.episode_store import LossLabelConfig, feature_vector
from rewind.environment import make_environment
from rewind.planner import PlannerSettings
from rewind.simulator import SimulatorAdapter
from rewind.state import FetchState
from rewind.study.planner_diagnosis import (
    PROJECT_ROOT,
    _build_immutable_seed_ledger,
    _d2_planner_settings,
    _fixed_skill_replay_parity,
    _first_divergence,
    _intervention_diagnostics,
    _loss_onset_from_trace,
    _ranking_metrics,
    build_root_split_manifest,
)


def _diagnosis_config() -> dict[str, object]:
    return {
        "candidate_seed_start": 9_900_000,
        "candidate_seed_count": 120,
        "split_salt": "test-finish02-root-assignment",
        "diagnosis_bucket_percent": 60,
        "validation_bucket_percent": 20,
    }


def test_root_assignment_is_stable_disjoint_and_seals_unopened_group() -> None:
    first = build_root_split_manifest(_diagnosis_config())
    second = build_root_split_manifest(_diagnosis_config())

    assert first["checksum_sha256"] == second["checksum_sha256"]
    assert first["groups"] == second["groups"]
    assert not set(first["groups"]["diagnosis"]) & set(first["groups"]["validation"])
    assert not set(first["groups"]["diagnosis"]) & set(first["groups"]["sealed_unopened"])
    assert len(first["assignments"]) == 120


def test_finish02_seed_ledger_proves_disjointness_from_historical_namespaces() -> None:
    split, ledger = _build_immutable_seed_ledger(PROJECT_ROOT, _diagnosis_config())
    start = ledger["finish02_candidate_range"]["start_inclusive"]
    end = ledger["finish02_candidate_range"]["end_exclusive"]

    assert ledger["overlap_check_passed"]
    assert ledger["phase09_exposed_root_rule"].startswith("Conservatively mark every Phase 04 candidate root")
    assert ledger["phase11_additional_train_roots"] == [3073, 3193]
    assert start == 9_900_000 and end == 9_900_120
    assert split["historical_seed_ledger_sha256"] == ledger["historical_sources"]["configs/study-v2-seeds.json"]["sha256"]
    for seed in range(start, end):
        assert not any(
            row["start_inclusive"] <= seed < row["end_exclusive"]
            for row in ledger["historical_namespace_ranges"]
        )


def test_d2_changes_only_predeclared_switching_weight() -> None:
    base = PlannerSettings(switching_weight=0.25)

    d2, changed = _d2_planner_settings(base, 0.75)

    assert changed == ["switching_weight"]
    assert d2.switching_weight == 0.75
    assert d2.short_horizon_steps == base.short_horizon_steps
    assert d2.selection_horizon_steps == base.selection_horizon_steps
    assert d2.skill_commitment_steps == base.skill_commitment_steps
    assert d2.maximum_interventions == base.maximum_interventions


def test_rank_metrics_give_half_credit_for_ties_and_report_top_regret() -> None:
    outcomes = [
        {"root_scene_id": "r1", "condition": "clean", "skill": "A", "predicted_cost": 1.0, "study_success": False},
        {"root_scene_id": "r1", "condition": "clean", "skill": "B", "predicted_cost": 1.0, "study_success": True},
        {"root_scene_id": "r1", "condition": "clean", "skill": "C", "predicted_cost": 2.0, "study_success": True},
    ]

    result = _ranking_metrics(outcomes)

    assert result["pairwise_comparison_count"] == 3
    assert result["pairwise_ranking_accuracy_tie_aware"] == 1 / 3
    assert result["top_choice_accuracy_tie_aware"] == 1.0
    assert result["top_choice_regret_study_success"] == 1.0


def test_loss_onset_uses_first_sustained_state_after_verified_lift() -> None:
    trace = []
    for state_index in range(1, 7):
        relative_z = 0.02 if state_index <= 2 else -0.04
        cube_z = 0.50 if state_index <= 2 else 0.43
        trace.append(
            {
                "state_index": state_index,
                "executed_stage": "lift" if state_index == 2 else "transport",
                "gripper_x_m": 0.0,
                "gripper_y_m": 0.0,
                "gripper_z_m": cube_z - relative_z,
                "cube_x_m": 0.0,
                "cube_y_m": 0.0,
                "cube_z_m": cube_z,
            }
        )

    result = _loss_onset_from_trace(
        trace,
        initial_object_z_m=0.40,
        config=LossLabelConfig(relative_drop_m=0.05, physical_separation_m=0.04, sustained_steps=3),
        minimum_lift_m=0.05,
        maximum_grasp_relative_drift_m=0.035,
    )

    assert result["verified_lift_state_index"] == 2
    assert result["loss_onset_state_index"] == 3
    assert result["loss_confirmation_state_index"] == 5


def test_first_divergence_reports_action_state_and_next_observation() -> None:
    left = [
        {"state_index": 1, "requested_action": "[0,0,0,0]", "gripper_x_m": 0.1, "gripper_y_m": 0.2, "gripper_z_m": 0.3,
         "cube_x_m": 0.4, "cube_y_m": 0.5, "cube_z_m": 0.6, "executed_skill": "CONTINUE"},
        {"state_index": 2, "requested_action": "[0,0,0,0]", "gripper_x_m": 0.1, "gripper_y_m": 0.2, "gripper_z_m": 0.3,
         "cube_x_m": 0.4, "cube_y_m": 0.5, "cube_z_m": 0.6, "executed_skill": "CONTINUE"},
    ]
    right = [dict(row) for row in left]
    right[1]["requested_action"] = "[1,0,0,0]"
    right[1]["executed_skill"] = "RETRY_FROM_ABOVE"

    result = _first_divergence(left, right)

    assert result["action_issued_at_state_index"] == 1
    assert result["next_observation_state_index"] == 2
    assert result["requested_action_max_abs_difference"] == 1.0


def test_first_divergence_accepts_policy_and_fork_trace_schemas() -> None:
    policy_trace = [
        {"state_index": 1, "requested_action": "[0,0,0,0]", "gripper_x_m": 0.1, "gripper_y_m": 0.2,
         "gripper_z_m": 0.3, "cube_x_m": 0.4, "cube_y_m": 0.5, "cube_z_m": 0.6},
    ]
    fork_trace = [
        {"state_index": 1, "requested_action": [0, 0, 0, 0], "gripper_position_m": [0.1, 0.2, 0.3],
         "cube_position_m": [0.4, 0.5, 0.6]},
    ]

    result = _first_divergence(policy_trace, fork_trace)

    assert result["divergence_found"] is False


def test_fixed_skill_parity_rejects_a_premature_handoff() -> None:
    actual = [
        {
            "state_index": 11,
            "requested_action": "[0.1,0,0,1]",
            "gripper_x_m": 0.1,
            "gripper_y_m": 0.2,
            "gripper_z_m": 0.3,
            "cube_x_m": 0.4,
            "cube_y_m": 0.5,
            "cube_z_m": 0.6,
            "executed_skill": "RETRY_FROM_ABOVE",
        }
    ]
    branch = [
        {
            "state_index": 11,
            "requested_action": [0.0, 0.0, 0.0, -1.0],
            "gripper_position_m": [0.1, 0.2, 0.3],
            "cube_position_m": [0.4, 0.5, 0.6],
            "executed_skill": "CONTINUE",
        }
    ]

    result = _fixed_skill_replay_parity(
        actual_row={"study_success": True},
        actual_trace=actual,
        branch_outcome={"study_success": False},
        branch_trace=branch,
        checkpoint_state_index=10,
    )

    assert result["first_mismatch"]["action_issued_at_state_index"] == 10
    assert not result["fixed_skill_fork_matches_B_until_next_intervention"]


def test_one_skill_fork_is_compared_only_until_b_retries() -> None:
    actual = [
        {"state_index": 11, "requested_action": "[0.1,0,0,1]", "gripper_x_m": 0.1, "gripper_y_m": 0.2,
         "gripper_z_m": 0.3, "cube_x_m": 0.4, "cube_y_m": 0.5, "cube_z_m": 0.6, "executed_skill": "RETRY_FROM_ABOVE"},
        {"state_index": 12, "requested_action": "[1,0,0,1]", "gripper_x_m": 0.2, "gripper_y_m": 0.2,
         "gripper_z_m": 0.3, "cube_x_m": 0.4, "cube_y_m": 0.5, "cube_z_m": 0.6, "executed_skill": "RETRY_FROM_ABOVE"},
    ]
    branch = [
        {"state_index": 11, "requested_action": [0.1, 0, 0, 1], "gripper_position_m": [0.1, 0.2, 0.3],
         "cube_position_m": [0.4, 0.5, 0.6], "executed_skill": "RETRY_FROM_ABOVE"},
        {"state_index": 12, "requested_action": [0, 0, 0, -1], "gripper_position_m": [0.2, 0.2, 0.3],
         "cube_position_m": [0.4, 0.5, 0.6], "executed_skill": "CONTINUE"},
    ]

    result = _fixed_skill_replay_parity(
        actual_row={"study_success": True},
        actual_trace=actual,
        branch_outcome={"study_success": False},
        branch_trace=branch,
        checkpoint_state_index=10,
        stop_before_state_index=12,
    )

    assert result["compared_B_trace_steps"] == 1
    assert result["B_restarts_before_baseline_handoff"]
    assert result["study_outcome_matches"] is None
    assert result["fixed_skill_fork_matches_B_until_next_intervention"]


def test_repeated_retry_stage_reset_and_count_are_recorded() -> None:
    trace = [
        {"state_index": 1, "executed_skill": "CONTINUE", "executed_stage": "approach", "decision": ""},
        {"state_index": 2, "executed_skill": "RETRY_FROM_ABOVE", "executed_stage": "settle", "decision": ""},
        {"state_index": 3, "executed_skill": "RETRY_FROM_ABOVE", "executed_stage": "approach_above", "decision": ""},
        {"state_index": 4, "executed_skill": "RETRY_FROM_ABOVE", "executed_stage": "lift", "decision": ""},
        {"state_index": 5, "executed_skill": "RETRY_FROM_ABOVE", "executed_stage": "settle", "decision": ""},
    ]

    result = _intervention_diagnostics(
        row={"intervention_count": 2, "study_success": True},
        trace=trace,
        policy="B",
        settings=PlannerSettings(),
        deadline=100,
    )

    assert [start["state_index"] for start in result["intervention_starts"]] == [1, 4]
    assert result["repeated_retry_count"] == 1


def test_snapshot_replay_restores_controller_and_action_delay_queue() -> None:
    environment_config = load_config(PROJECT_ROOT / "configs" / "default.toml")
    controller_config = load_controller_config(PROJECT_ROOT / "configs" / "controller.toml")
    seed = 71_000_123  # Utility-test seed is outside every Finish 02 candidate range.
    original = make_environment(environment_config)
    restored_environment = make_environment(environment_config)
    try:
        observation, _ = original.reset(seed=seed)
        state = FetchState.from_observation(observation, float(original.unwrapped.dt))
        controller = ScriptedFetchController(
            controller_config, state, original.action_space, float(original.unwrapped.distance_threshold)
        )
        event = DisturbanceEvent(kind="action_delay", start_step=3, duration_steps=3, delay_steps=2)
        executor = DisturbanceExecutor(original.unwrapped, original.action_space, (event,))
        adapter = SimulatorAdapter(original, environment_config)
        prefix = []
        for control_step in (1, 2):
            controller.observe(state)
            action = controller.act(state)
            transition, requested, _ = executor.step(original, action, control_step)
            observation = transition[0]
            state = FetchState.from_observation(observation, float(original.unwrapped.dt))
            controller.observe(state)
            prefix.append(requested)
        snapshot = adapter.capture(
            seed=seed,
            last_observation=observation,
            controller=controller,
            pending_actions=executor.pending_actions,
            action_prefix=np.asarray(prefix, dtype=np.float32),
            disturbance_schedule=(event,),
        )
        np.testing.assert_array_equal(snapshot.arrays["pending_actions"], executor.pending_actions)
        assert snapshot.arrays["pending_actions"].shape == (2, 4)

        restored_adapter = SimulatorAdapter(restored_environment, environment_config)
        restored_observation = restored_adapter.restore(snapshot, method="action_prefix_replay")
        restored_state = FetchState.from_observation(
            restored_observation, float(restored_environment.unwrapped.dt)
        )
        np.testing.assert_allclose(feature_vector(restored_state), feature_vector(state), rtol=0.0, atol=1e-8)
        restored_controller = ScriptedFetchController(
            controller_config,
            restored_state,
            restored_environment.action_space,
            float(restored_environment.unwrapped.distance_threshold),
        )
        restored_controller.load_state_dict(snapshot.metadata["controller_state"])
        assert restored_controller.state_dict() == controller.state_dict()
        restored_executor = DisturbanceExecutor(
            restored_environment.unwrapped,
            restored_environment.action_space,
            (event,),
            pending_actions=snapshot.arrays["pending_actions"],
        )
        np.testing.assert_array_equal(restored_executor.pending_actions, executor.pending_actions)

        controller.observe(state)
        restored_controller.observe(restored_state)
        original_action = controller.act(state)
        restored_action = restored_controller.act(restored_state)
        np.testing.assert_array_equal(original_action, restored_action)
        original_transition, _, original_applied = executor.step(original, original_action, 3)
        restored_transition, _, restored_applied = restored_executor.step(
            restored_environment, restored_action, 3
        )
        np.testing.assert_array_equal(original_applied, restored_applied)
        original_features = feature_vector(
            FetchState.from_observation(original_transition[0], float(original.unwrapped.dt))
        )
        restored_features = feature_vector(
            FetchState.from_observation(restored_transition[0], float(restored_environment.unwrapped.dt))
        )
        np.testing.assert_allclose(original_features, restored_features, rtol=0.0, atol=1e-8)
    finally:
        original.close()
        restored_environment.close()