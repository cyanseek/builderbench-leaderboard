"""Adapter for BuilderBench at the revision named below.

Run with the BuilderBench checkout on PYTHONPATH. Only the agent factory
and the config resolver need a new case. No changes to the simulator,
logger, action parser, score computation or episode termination.
"""

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import subprocess

import run
import utils
from agents.client import LLMResponse

import planner


UPSTREAM = "de9130b983236fc4b97ea8121801d09417e410dc"
AGENT = "geometric-planner"
MODEL = "cyanseek-blocks"
ROOT = Path(run.__file__).resolve().parent


def check_upstream():
    def git(*args):
        return subprocess.check_output(["git", "-C", str(ROOT), *args], text=True).strip()

    if git("rev-parse", "HEAD") != UPSTREAM or git("status", "--porcelain", "--untracked-files=no"):
        raise RuntimeError("Use the specified, unmodified BuilderBench checkout")
    if (ROOT / "SECRETS").is_file():
        raise RuntimeError("Use a clean checkout without a SECRETS file. This agent needs no keys.")


@dataclass(frozen=True)
class ControllerConfig:
    policy: str
    sha256: str


def resolve(config):
    if config.agent_config.agent_name != AGENT:
        raise ValueError("unexpected agent")
    digest = hashlib.sha256(Path(planner.__file__).read_bytes()).hexdigest()
    return ControllerConfig("planner.act", digest)


class Agent:
    def reset(self, terminal_obs=None, terminal_info=None):
        self.commands = None

    def act(self, obs, info):
        # Only the language observation is passed to the controller.
        if self.commands is None:
            self.commands = planner.act(obs)
            update = None
        else:
            update = obs
        try:
            cmd = self.commands.send(update)
        except StopIteration:
            # Do not cut an episode short even if a construction fails.
            cmd = {"type": "low_level", "action": [0.0] * 5}
        return LLMResponse(MODEL, json.dumps(cmd, allow_nan=False), "stop", 0, 0, "")


def create_agent(config, env_system_prompt=None):
    resolve(config)
    return Agent()


def evaluate(task, output):
    if not re.fullmatch(r"cube-[1-9][0-9]*-task-[1-9][0-9]*", task):
        raise ValueError("invalid level ID")
    check_upstream()
    cfg = run.Args(
        level_id=task, output_dir=str(output), seed=0, num_episodes=1, record_video=False
    )
    cfg.agent_config.agent_name = AGENT
    cfg.llm_config.client_name = "local"
    cfg.llm_config.model_id = MODEL
    cfg.llm_config.base_url = ""
    target = output / AGENT / MODEL / f"{task}-seed-0"
    target.mkdir(parents=True, exist_ok=False)
    factory, resolver = run.create_agent, utils.resolve_agent_config
    try:
        run.create_agent = create_agent
        utils.resolve_agent_config = resolve
        run.main(cfg)
    finally:
        run.create_agent = factory
        utils.resolve_agent_config = resolver
    row = json.loads((target / "eval_summary.jsonl").read_text())
    meta = json.loads((target / "run_metadata.json").read_text())
    if meta["builderbench_git_commit"] != UPSTREAM:
        raise RuntimeError("metadata mismatch")
    if row["episode_idx"] != 0 or row["num_actions"] != row["steps"]:
        raise RuntimeError("unexpected episode dimensions")
    print("evaluated", task, row["success"], row["steps"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("task")
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    evaluate(args.task, args.output)
