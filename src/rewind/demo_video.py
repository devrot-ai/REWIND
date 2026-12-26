from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from rewind.config import EnvironmentConfig
from rewind.control_config import ControllerConfig
from rewind.controller import CONTROLLER_VERSION, ScriptedFetchController
from rewind.environment import make_environment
from rewind.state import FetchState


def export_development_demo(
    *,
    config: EnvironmentConfig,
    controller_config: ControllerConfig,
    seed_file: Path,
    output_path: Path,
    seconds: int = 30,
    fps: int = 25,
) -> dict[str, Any]:
    if isinstance(seconds, bool) or seconds < 30 or seconds > 60:
        raise ValueError("The development demonstration must be 30 to 60 seconds long.")
    if fps != 25:
        raise ValueError("The frozen demonstration uses 25 rendered frames per second.")
    try:
        from PIL import Image, ImageDraw, ImageFont
    except ImportError as error:
        raise RuntimeError("Install the render extra (Pillow) to export the demonstration GIF.") from error

    seed_doc = json.loads(Path(seed_file).read_text(encoding="utf-8"))
    accepted_seeds = [int(value) for value in seed_doc.get("accepted_seed_ids", [])]
    title_frames = 2 * fps
    total_frames = seconds * fps
    episode_frames = int(config.max_episode_steps)
    scene_count, endcard_count = divmod(total_frames - title_frames, episode_frames)
    if scene_count <= 0 or scene_count > len(accepted_seeds):
        raise ValueError("Development seed file does not have enough accepted scenes for this duration.")

    size = (256, 256)
    frames: list[Image.Image] = []

    def card(title: str, subtitle: str) -> Image.Image:
        image = Image.new("RGB", size, (20, 28, 40))
        draw = ImageDraw.Draw(image)
        font = ImageFont.load_default()
        draw.text((14, 90), title, fill=(255, 255, 255), font=font)
        draw.text((14, 122), subtitle, fill=(180, 218, 255), font=font)
        draw.text((14, 232), "SIMULATION ONLY", fill=(255, 198, 102), font=font)
        return image.quantize(colors=128, method=Image.Quantize.MEDIANCUT)

    opening = card("REWIND", "FetchPickAndPlace-v4 | scripted baseline")
    frames.extend([opening.copy() for _ in range(title_frames)])
    episode_results: list[dict[str, Any]] = []
    for seed in accepted_seeds[:scene_count]:
        environment = make_environment(config, render_mode="rgb_array")
        try:
            observation, _ = environment.reset(seed=seed)
            dt = float(environment.unwrapped.dt)
            state = FetchState.from_observation(observation, dt)
            lift = float(state.desired_goal[2] - state.object_position[2])
            if lift < 0.10:
                raise ValueError(f"Pinned development seed {seed} no longer satisfies the airborne-goal filter.")
            controller = ScriptedFetchController(
                controller_config,
                state,
                environment.action_space,
                float(environment.unwrapped.distance_threshold),
            )
            study_success = False
            goal_hold = 0
            for step in range(episode_frames):
                controller.observe(state)
                action = controller.act(state)
                observation, _, terminated, truncated, _ = environment.step(action)
                state = FetchState.from_observation(observation, dt)
                goal_hold = goal_hold + 1 if np.linalg.norm(state.object_position - state.desired_goal) < environment.unwrapped.distance_threshold else 0
                if goal_hold >= 5 and controller.has_lifted:
                    study_success = True
                frame = environment.render()
                if frame is None or frame.ndim != 3 or frame.shape[2] != 3:
                    raise RuntimeError("MuJoCo did not provide an RGB frame for the development demonstration.")
                image = Image.fromarray(np.asarray(frame, dtype=np.uint8), mode="RGB").resize(size)
                draw = ImageDraw.Draw(image)
                draw.rectangle((0, 0, size[0], 24), fill=(0, 0, 0))
                draw.text((8, 6), f"seed {seed} | step {step + 1:03d}/100 | {controller.stage.value}", fill=(255, 255, 255), font=ImageFont.load_default())
                draw.rectangle((8, 238, size[0] - 8, 254), fill=(0, 0, 0))
                draw.text((12, 241), "SIMULATION ONLY  |  airborne-goal subset", fill=(255, 198, 102), font=ImageFont.load_default())
                frames.append(image.quantize(colors=128, method=Image.Quantize.MEDIANCUT))
                if terminated or truncated:
                    # Preserve a fixed scene duration and make early endings visible rather than inventing states.
                    blank = card(f"seed {seed} ended at step {step + 1}", "remaining segment intentionally blank")
                    frames.extend(blank.copy() for _ in range(episode_frames - step - 1))
                    break
            episode_results.append({"seed": seed, "study_success": study_success, "verified_lift": bool(controller.has_lifted), "goal_hold_steps_at_end": goal_hold})
        finally:
            environment.close()

    if endcard_count:
        endcard = card("DEVELOPMENT DEMO", f"{scene_count} scenes | {seconds} seconds | not evaluation")
        frames.extend(endcard.copy() for _ in range(endcard_count))
    if len(frames) != total_frames:
        raise RuntimeError(f"Demonstration frame count mismatch: expected {total_frames}, got {len(frames)}.")

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(
        output,
        format="GIF",
        save_all=True,
        append_images=frames[1:],
        duration=round(1000 / fps),
        loop=0,
        optimize=True,
    )
    digest = hashlib.sha256(output.read_bytes()).hexdigest()
    metadata = {
        "schema_id": "rewind-development-demo-v1",
        "duration_seconds": seconds,
        "frames": len(frames),
        "frames_per_second": fps,
        "frame_size_pixels": list(size),
        "environment": config.id,
        "controller_version": CONTROLLER_VERSION,
        "cohort": "pinned development airborne-goal scenes only",
        "evidence_class": "illustrative demo; not benchmark evidence",
        "scenes": episode_results,
        "gif_sha256": digest,
        "artifact": output.name,
    }
    output.with_suffix(".json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return metadata