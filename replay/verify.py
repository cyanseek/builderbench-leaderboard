"""Replay official episode CSV files on a fresh, unmodified simulator.

This program never imports the controller. Per-step verification compares
the text, gripper/target flags, done flag and action count against the CSV.
The optional video renderer sees only the environment being replayed.
"""

import argparse
import ast
from collections import deque
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
import random
import re
import subprocess

import mujoco
import numpy as np
from builderbench.creative_cube_env import CreativeCubeEnv
from builderbench.creative_cube_language_env import CreativeCubeLanguageWrapper


def frame(raw, camera):
    return raw.render(camera=camera)


def replay(directory, ref, video_path=None):
    level = ref["task"]
    assert re.fullmatch(r"cube-[1-9]\d*-task-[1-9]\d*", level)
    filename = directory / (level + ".csv.gz")
    csv_data = gzip.decompress(filename.read_bytes())
    assert hashlib.sha256(csv_data).hexdigest() == ref["csv_sha256"]
    rows = csv.DictReader(io.StringIO(csv_data.decode("utf-8"), newline=""))
    np.random.seed(0)
    random.seed(0)
    raw = CreativeCubeEnv(level, width=960, height=720)
    wrapped = CreativeCubeLanguageWrapper(raw)
    n = int(level.split("-")[1])
    writer = None
    try:
        wrapped.reset(seed=0)
        obs, info = wrapped.reset()
        mask = np.array(raw._goal_masks, dtype=bool)
        home = bool(raw.cur_task_info["return_defaults"])
        goals = np.asarray([raw._data.mocap_pos[i].copy() for i in raw._cube_target_mocap_ids])
        recent = deque(maxlen=25)
        step = 0
        episode_return = 0.0
        term = cut = False
        if video_path:
            if video_path.exists():
                raise FileExistsError(video_path)
            camera = mujoco.MjvCamera()
            mujoco.mjv_defaultCamera(camera)
            camera.lookat[:] = [0.436, 0, 0.068]
            camera.distance = 1.035
            camera.azimuth = 19.0
            camera.elevation = -41.0
            writer = subprocess.Popen(
                [
                    "ffmpeg",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-nostdin",
                    "-threads",
                    "1",
                    "-f",
                    "rawvideo",
                    "-pixel_format",
                    "rgb24",
                    "-video_size",
                    "960x720",
                    "-framerate",
                    "25",
                    "-i",
                    "pipe:0",
                    "-an",
                    "-vcodec",
                    "libx264",
                    "-threads",
                    "1",
                    "-crf",
                    "17",
                    "-preset",
                    "fast",
                    "-pix_fmt",
                    "yuv420p",
                    "-movflags",
                    "+faststart",
                    "-n",
                    str(video_path),
                ],
                stdin=subprocess.PIPE,
            )
            for _ in range(18):
                writer.stdin.write(frame(raw, camera).tobytes())
        for row in rows:
            assert obs == row["Observation"], (level, step, "observation")
            assert row["Done"] == str(bool(term or cut))
            hand = bool(info["privileged/effector_success"][0])
            assert str(hand) == row["End effector success"]
            flags = []
            for j in range(n):
                present = bool(info[f"privileged/block_{j}_success"][0])
                easy = bool(info[f"privileged/block_{j}_easy_success"][0])
                assert str(present) == row[f"Success_block_{j}"]
                assert str(easy) == row[f"Easy_Success_block_{j}"]
                flags.append(present)
            if all(flags):
                actual = np.asarray([info[f"privileged/block_{j}_pos"] for j in range(n)]).reshape(
                    (n, 3)
                )
                errors = np.linalg.norm((actual - goals)[mask], axis=1)
                distance = float(np.linalg.norm(info["proprio/effector_pos"] - [0.3, 0, 0.25]))
                assert np.max(errors) <= 0.005 and (not home or (distance <= 0.05) == hand)
                recent.append((float(np.max(errors)), distance, hand))
            else:
                recent.clear()
            if term or cut:
                assert row["Action"] == "NA" and next(rows, None) is None
                break
            assert row["Input tokens"] == row["Output tokens"] == "0"
            data = ast.literal_eval(row["Action"])
            assert set(data) == {"type", "action"} and data["type"] == "low_level"
            assert len(data["action"]) == 5 and all(-1.0 <= v <= 1.0 for v in data["action"])
            cmd, valid = wrapped.check_action_validity(json.dumps(data, allow_nan=False))
            assert valid and cmd == data
            obs, reward, term, cut, info = wrapped.step(cmd, render=False)
            assert info["action_steps"] == 1
            episode_return += float(reward)
            step += 1
            if writer and step % 25 == 0:
                writer.stdin.write(frame(raw, camera).tobytes())
        else:
            raise AssertionError("Episode has no terminal row")
        if writer:
            image = frame(raw, camera)
            for _ in range(38):
                writer.stdin.write(image.tobytes())
        ok = all(flags) and hand
        assert ref["success"] == ok and ref["steps"] == step and ref["return"] == episode_return
        assert int(mask.sum()) == ref["targets"] and ref["arm_required"] == home
        assert ref["arm_ok"] == hand and ref["placed"] == sum(
            b for j, b in enumerate(flags) if mask[j]
        )
        if ok:
            assert term and not cut and len(recent) == 25 and all(v[2] for v in recent)
        return dict(
            task=level,
            steps=step,
            terminated=bool(term),
            truncated=bool(cut),
            final_success=ok,
            blocks=all(flags),
            arm_required=home,
            arm_ok=hand,
            hold_samples=len(recent),
            max_block_error_mm=round(1000 * max(v[0] for v in recent), 6) if recent else None,
            max_home_error_mm=(
                round(1000 * max(v[1] for v in recent), 6) if home and recent else None
            ),
        )
    finally:
        if writer:
            writer.stdin.close()
            assert writer.wait(timeout=60) == 0
        wrapped.close()


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Keep assertions enabled")
    cli = argparse.ArgumentParser()
    cli.add_argument("--records", type=Path, default=Path("records"))
    cli.add_argument("--task", help="Omit to replay all 51 puzzles")
    cli.add_argument("--video", type=Path, help="Optional MP4 for a single puzzle")
    cli.add_argument("--out", type=Path, help="Write verification summary after replay")
    args = cli.parse_args()
    data = json.loads((args.records / "results.json").read_text())
    assert len(data) == len({row["task"] for row in data}) == 51
    if args.video and not args.task:
        cli.error("Specify one task for video")
    if args.task:
        data = [row for row in data if row["task"] == args.task]
        assert len(data) == 1
    checks = []
    for item in data:
        report = replay(args.records, item, args.video)
        checks.append(report)
        print(json.dumps(report), flush=True)
    if args.out:
        with args.out.open("x") as f:
            json.dump(checks, f, indent=2)
    print(
        "Verified",
        len(checks),
        "episodes with",
        sum(x["final_success"] for x in checks),
        "successful",
    )
