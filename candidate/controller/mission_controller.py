"""
PROJECT ATLAS — Python Candidate Mission Controller (INCOMPLETE STARTER)

Prefer Python over JavaScript?
1. Open `candidate/atlas.config.json` and set:
     "mode": "command",
     "command": "python candidate/controller/mission_controller.py"
2. Implement `run_mission(client)` below using the documented low-level tools.
3. Run `npm run sim -- --scenario baseline --seed 42`, `npm run dev` (3D dashboard!),
   `npm run benchmark`, and `npm run validate -- --level 1` — everything works identically!
"""

import sys
from pathlib import Path

# Allow importing the zero-dependency SDK client from sdk/python/
REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "sdk" / "python"))

from atlas_client import AtlasClient  # noqa: E402


def run_mission(client: AtlasClient) -> None:
    env = client.scan_environment()["data"]
    state = client.get_robot_state()["data"]
    print(f"[python-starter] Scenario: {env['scenarioId']} | TCP: {state['endEffectorPose']['position']}")

    # TODO (Level 1):
    # 1. Inspect env["objects"], env["destination"], and env["obstacles"].
    # 2. Design and execute a collision-free pick-and-place sequence.
    # 3. Verify grasp and release with client.inspect_gripper() and client.get_mission_status().
    print("[python-starter] Mission controller is not yet implemented.")


if __name__ == "__main__":
    atlas = AtlasClient()
    run_mission(atlas)
    
