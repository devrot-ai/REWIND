from __future__ import annotations

import os
from pathlib import Path
import sys
from typing import Any, Mapping

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from rewind.replay_viewer import ReplayViewerError, branch_state_at, validate_demo_bundle


def _bundle_path() -> Path | None:
    configured = os.environ.get("REWIND_DEMO_BUNDLE")
    if configured:
        return Path(configured)
    arguments = list(sys.argv[1:])
    if "--" in arguments:
        arguments = arguments[arguments.index("--") + 1 :]
    for index, value in enumerate(arguments[:-1]):
        if value == "--bundle":
            return Path(arguments[index + 1])
    return None


def _load_branch(bundle_path: Path, branch: Mapping[str, Any]) -> dict[str, np.ndarray]:
    path = (bundle_path.parent / str(branch["arrays_file"])).resolve()
    try:
        with np.load(path, allow_pickle=False) as archive:
            return {name: archive[name] for name in archive.files}
    except (OSError, ValueError, KeyError) as error:
        raise ReplayViewerError(f"Cannot load exported branch arrays: {error}") from error


def _state_caption(arrays: Mapping[str, np.ndarray], step: int, elapsed_s: float, side: str) -> str:
    state = branch_state_at(arrays, step)
    if state is None:
        final_index = int(np.asarray(arrays["observations"]).shape[0] - 1)
        return f"{side} ended at s[{final_index}]; no observation at s[{step}] ({elapsed_s:.3f} s)."
    gripper = ", ".join(f"{value:.3f}" for value in state[0:3])
    obj = ", ".join(f"{value:.3f}" for value in state[3:6])
    return f"s[{step}] · {elapsed_s:.3f} s · gripper [{gripper}] m · object [{obj}] m"


def _scenario_axis_ranges(scenario: Mapping[str, Any], branches: Mapping[str, Mapping[str, np.ndarray]]) -> tuple[list[float], list[float]]:
    x_values: list[np.ndarray] = []
    z_values: list[np.ndarray] = []
    for arrays in branches.values():
        observations = np.asarray(arrays["observations"], dtype=np.float64)
        x_values.extend((observations[:, 0], observations[:, 3]))
        z_values.extend((observations[:, 2], observations[:, 5]))
        x_values.append(observations[0, 28:29])
        z_values.append(observations[0, 30:31])
    x_all = np.concatenate(x_values)
    z_all = np.concatenate(z_values)
    x_pad = max(0.03, float(np.ptp(x_all)) * 0.08)
    z_pad = max(0.03, float(np.ptp(z_all)) * 0.08)
    return [float(np.min(x_all) - x_pad), float(np.max(x_all) + x_pad)], [float(np.min(z_all) - z_pad), float(np.max(z_all) + z_pad)]


def _trajectory_figure(
    scenario: Mapping[str, Any],
    branch: Mapping[str, Any],
    arrays: Mapping[str, np.ndarray],
    step: int,
    elapsed_s: float,
    control_period_s: float,
    x_range: list[float],
    z_range: list[float],
    side: str,
) -> go.Figure:
    observations = np.asarray(arrays["observations"], dtype=np.float64)
    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=observations[:, 0],
            y=observations[:, 2],
            mode="lines",
            name="Gripper · actual simulated motion",
            line={"color": "#2d6cdf", "width": 2},
        )
    )
    figure.add_trace(
        go.Scatter(
            x=observations[:, 3],
            y=observations[:, 5],
            mode="lines",
            name="Object · actual simulated motion",
            line={"color": "#ed7d3a", "width": 2},
        )
    )
    initial = observations[0]
    figure.add_trace(
        go.Scatter(
            x=[initial[28]],
            y=[initial[30]],
            mode="markers",
            name="Goal",
            marker={"color": "#222222", "symbol": "x", "size": 10},
        )
    )

    marker_config = (
        ("disturbance_state_index", "Disturbance", "star", "#c43c39"),
        ("first_reactive_warning_state_index", "First reactive trigger", "diamond", "#8055a5"),
        ("branch_state_index", "Branch point", "square", "#1c8b67"),
        ("loss_onset_state_index", "Loss onset", "x", "#aa2635"),
        ("successful_hold_state_index", "Successful hold begins", "circle", "#218838"),
    )
    for key, label, symbol, color in marker_config:
        index = (branch.get("markers") or {}).get(key)
        if index is None or not 0 <= int(index) < observations.shape[0]:
            continue
        state = observations[int(index)]
        figure.add_trace(
            go.Scatter(
                x=[state[3]],
                y=[state[5]],
                mode="markers+text",
                text=[label],
                textposition="top center",
                name=f"{label} · s[{index}]",
                marker={"color": color, "symbol": symbol, "size": 10},
                hovertemplate=f"{label}<br>state s[{index}]<br>t={int(index) * control_period_s:.3f} s<extra></extra>",
            )
        )

    current = branch_state_at(arrays, step)
    if current is not None:
        figure.add_trace(
            go.Scatter(
                x=[current[0], current[3]],
                y=[current[2], current[5]],
                mode="markers",
                name=f"Current s[{step}]",
                marker={"color": ["#2d6cdf", "#ed7d3a"], "size": 11, "line": {"color": "white", "width": 1}},
            )
        )

    predicted = arrays.get("predicted_observations")
    if predicted is not None:
        predictions = np.asarray(predicted, dtype=np.float64)
        if predictions.ndim == 2 and predictions.shape[1] == 31 and np.isfinite(predictions).all():
            figure.add_trace(
                go.Scatter(
                    x=predictions[:, 3],
                    y=predictions[:, 5],
                    mode="lines",
                    name="Learned predicted object path",
                    line={"color": "#ed7d3a", "width": 2, "dash": "dash"},
                )
            )

    figure.update_layout(
        title=f"{side}: {branch.get('policy', 'recorded branch')} · {branch.get('study_outcome', {}).get('study_success')}",
        height=400,
        margin={"l": 35, "r": 15, "t": 50, "b": 35},
        legend={"orientation": "h", "yanchor": "bottom", "y": -0.48},
        uirevision=str(scenario.get("case_id")),
    )
    figure.update_xaxes(title_text="World X (m)", range=x_range, constrain="domain")
    figure.update_yaxes(title_text="World Z (m)", range=z_range, scaleanchor="x", scaleratio=1)
    return figure


def _render_planner_probe(probe: Mapping[str, Any] | None) -> None:
    st.subheader("Saved Phase 07 planner checkpoint")
    if not probe:
        st.info("No compatible Phase 07 planner report was included in this export. Planner costs and learned-model decisions are unavailable here.")
        return
    st.caption(
        f"{probe['root_scene_id']} · seed {probe['seed']} · s[{probe['state_index']}] ({probe['snapshot_phase']}) · "
        f"{probe['dynamics_model_version']} · {probe['risk_model_version']} · mode {probe['execution_mode']}"
    )
    st.write(
        f"Chosen by cost: **{probe['chosen_by_cost']}**; executed after warning gate: "
        f"**{probe['executed_after_warning_gate']}**. {probe['selection_reason']}"
    )
    st.caption(
        f"Saved warning score {probe.get('warning_score')} vs threshold {probe.get('warning_threshold')}; "
        f"warning active: {probe.get('warning_active')}."
    )
    candidates = []
    for candidate in probe.get("eligible_candidates", []):
        terms = candidate.get("selection_horizon_terms") or {}
        outcome = candidate.get("actual_outcome") or {}
        candidates.append(
            {
                "candidate": candidate.get("skill"),
                "eligible": candidate.get("eligible"),
                "cost (30-step horizon)": candidate.get("selection_horizon_cost"),
                "support cost": terms.get("support_loss_cost"),
                "goal-distance cost": terms.get("goal_distance_cost"),
                "control-effort cost": terms.get("control_effort_cost"),
                "switching cost": terms.get("switching_cost"),
                "uncertainty cost": terms.get("uncertainty_cost"),
                "privileged outcome": "success" if outcome.get("study_success") is True else "failure" if outcome else "not evaluated",
                "final goal error (m)": outcome.get("final_goal_distance_m"),
                "state trace": candidate.get("trajectory_state"),
            }
        )
    if candidates:
        st.dataframe(candidates, width="stretch", hide_index=True)
    st.caption(
        "Predicted costs are dimensionless model scores, not probabilities. This one-decision privileged branch reference has no saved state arrays and is not policy performance."
    )


def render_viewer(bundle_path: Path) -> None:
    st.title("REWIND · Interactive counterfactual replay")
    try:
        bundle = validate_demo_bundle(bundle_path)
    except ReplayViewerError as error:
        st.error(f"Replay bundle unavailable: {error}")
        return

    st.caption(
        f"Store {bundle.get('dataset_store_id')} · requested split {bundle.get('requested_split')} · "
        "precomputed saved episodes only; no simulation or model inference runs in this page."
    )
    if bundle.get("render_mode") != "plot_only":
        st.info(bundle.get("render_note", "Video renderer is unavailable; using plot-only replay."))
    else:
        st.info(bundle.get("render_note", "Plot-only replay; matching video frames are unavailable."))

    cases = bundle.get("cases", [])
    if not cases:
        st.warning("This export has no replay cases. Nothing will be synthesized or inferred.")
        _render_planner_probe(bundle.get("planner_probe"))
        return

    case_by_id = {str(case["case_id"]): case for case in cases}
    case_ids = list(case_by_id)
    selected_id = st.selectbox(
        "Replay case / precomputed alternative",
        options=case_ids,
        format_func=lambda key: case_by_id[key]["title"],
        key="replay_case",
    )
    scenario = case_by_id[selected_id]
    branches = {
        side: _load_branch(bundle_path, metadata)
        for side, metadata in scenario["branches"].items()
    }
    baseline = branches["baseline"]
    alternatives = [key for key in branches if key != "baseline"]
    if not alternatives:
        st.warning("This scenario has no recorded alternative branch.")
        return
    alternative_id = st.selectbox(
        "Right-pane stored alternative",
        options=alternatives,
        format_func=lambda key: f"{branches[key].get('policy')} · {branches[key].get('trajectory_id')}",
        key=f"alternative_{selected_id}",
    )
    alternative = branches[alternative_id]
    max_step = max(np.asarray(arrays["observations"]).shape[0] - 1 for arrays in (baseline, alternative))
    branch_point = min(max_step, int(scenario.get("branch_state_index", 0)))
    step = st.slider("Shared replay step", min_value=0, max_value=max_step, value=branch_point, step=1, key="shared_replay_step")
    elapsed_s = float(step) * float(bundle["control_period_s"])

    top = st.columns(6)
    event = scenario.get("disturbance") or {}
    event_label = (
        f"{event.get('kind')} · action {event.get('event_start_step_1_based')}"
        if event
        else "none recorded"
    )
    fields = (
        ("Scene", scenario.get("root_scene_id", "unknown")),
        ("Seed", scenario.get("seed", "unknown")),
        ("Disturbance", event_label),
        ("Controller", scenario.get("controller_version", "unknown")),
        ("Model version", scenario.get("model_version") or "not used for paired branches"),
        ("Data type", "actual simulated physics · scripted policies"),
    )
    for column, (label, value) in zip(top, fields):
        column.metric(label, str(value))
    st.caption(
        f"Curated source: {scenario.get('selection_source')} · pair {scenario.get('pair_id')} · "
        f"parents baseline={scenario['branches']['baseline'].get('parent_trajectory_id') or 'root'}, "
        f"alternative={scenario['branches'][alternative_id].get('parent_trajectory_id') or 'root'}."
    )

    x_range, z_range = _scenario_axis_ranges(scenario, {"baseline": baseline, alternative_id: alternative})
    left, right = st.columns(2, gap="medium")
    with left:
        st.subheader("Continued baseline")
        st.caption(_state_caption(baseline, step, elapsed_s, "Baseline"))
        st.plotly_chart(
            _trajectory_figure(
                scenario,
                scenario["branches"]["baseline"],
                baseline,
                step,
                elapsed_s,
                float(bundle["control_period_s"]),
                x_range,
                z_range,
                "Continued baseline",
            ),
            width="stretch",
            key=f"baseline_plot_{selected_id}",
        )
    with right:
        st.subheader("Selected alternative")
        st.caption(_state_caption(alternative, step, elapsed_s, "Alternative"))
        st.plotly_chart(
            _trajectory_figure(
                scenario,
                scenario["branches"][alternative_id],
                alternative,
                step,
                elapsed_s,
                float(bundle["control_period_s"]),
                x_range,
                z_range,
                "Selected alternative",
            ),
            width="stretch",
            key=f"alternative_plot_{selected_id}_{alternative_id}",
        )

    st.subheader("Checkpoint decision record")
    st.write(
        f"Branch point: **s[{scenario['branch_state_index']}]** ({scenario['branch_state_index'] * bundle['control_period_s']:.3f} s). "
        f"Recorded selected skill: **{scenario.get('selected_skill')}**. {scenario.get('selection_reason')}"
    )
    if scenario.get("eligible_skills") is None:
        st.caption("Phase 04 did not persist model-ranked skill eligibility or predicted cost terms for these reactive-policy pairs; those fields are intentionally blank.")
    st.dataframe(
        [
            {"policy": "continued baseline", "study outcome": "success" if scenario.get("baseline_study_success") else "failure", "recorded result": scenario["branches"]["baseline"]["study_outcome"].get("failure_reason") or "completed"},
            {"policy": "selected alternative", "study outcome": "success" if scenario.get("recovery_study_success") else "failure", "recorded result": scenario["branches"]["recovery"]["study_outcome"].get("failure_reason") or "completed"},
        ],
        width="stretch",
        hide_index=True,
    )
    markers = scenario["branches"][alternative_id].get("markers", {})
    marker_rows = []
    marker_titles = (
        ("disturbance_state_index", "Disturbance (pre-action state)"),
        ("first_reactive_warning_state_index", "First reactive trigger (not learned warning)"),
        ("branch_state_index", "Branch point"),
        ("loss_onset_state_index", "Verified loss-of-grasp onset"),
        ("successful_hold_state_index", "Final successful-hold region begins"),
    )
    for key, label in marker_titles:
        index = markers.get(key)
        if index is not None:
            marker_rows.append({"event": label, "state index": index, "elapsed time (s)": round(index * float(bundle["control_period_s"]), 3)})
    if marker_rows:
        st.dataframe(marker_rows, width="stretch", hide_index=True)
    else:
        st.caption("No event/hold markers were saved for this branch; absence is shown as blank, not inferred.")

    _render_planner_probe(bundle.get("planner_probe"))
    st.subheader("Pilot aggregate · separate from curated clips")
    benchmark = bundle.get("benchmark_results") or {}
    st.caption(benchmark.get("title", "No aggregate benchmark data recorded."))
    aggregate_rows = []
    for label, key in (("Clean baseline", "clean_baseline"), ("Disturbed baseline", "disturbed_baseline"), ("Reactive recovery", "reactive_recovery")):
        value = benchmark.get(key) or {}
        aggregate_rows.append({"cohort": label, "successes": value.get("successes"), "episodes": value.get("episodes")})
    if aggregate_rows:
        st.dataframe(aggregate_rows, width="stretch", hide_index=True)
    st.caption("No final held-out benchmark has been run; these pilot counts are not final evaluation results.")
    recompute = bundle.get("recompute") or {}
    st.subheader("New checkpoint recomputation")
    st.info(
        f"{recompute.get('status', 'unavailable')}: {recompute.get('note', 'No recompute worker is connected.')}. "
        f"If implemented, cache identity is bound to {', '.join(recompute.get('cache_key_fields', []))}."
    )


def main() -> None:
    st.set_page_config(page_title="REWIND · Interactive replay", layout="wide", initial_sidebar_state="collapsed")
    path = _bundle_path()
    if path is None:
        st.title("REWIND · Interactive counterfactual replay")
        st.error("Pass a precomputed bundle with `-- --bundle <path-to-replay-demo.json>`.")
        return
    render_viewer(path)


if __name__ == "__main__":
    main()