"""One robot per training/evaluation process, so compiled tensor shapes stay fixed."""
import sys

MOTION_DIRS = {"g1": "data/bones_seed/g1_50hz", "hunter130": "data/hunter130_50hz"}
ROBOTS = tuple(MOTION_DIRS)
ROBOT = "g1"


def select_robot(name: str):
    """Call before importing the robot-dependent modules (the entry points do this)."""
    global ROBOT
    if name not in ROBOTS:
        raise ValueError(f"Unknown robot: {name}")
    if ROBOT != name and "mimicnow.robot" in sys.modules:
        raise RuntimeError("Select a robot before importing mimicnow.robot. Use a fresh process to switch robots.")
    ROBOT = name
