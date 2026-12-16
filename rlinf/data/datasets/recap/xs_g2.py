"""Read-only XS single-task adapter for ReCap. No metadata or sidecar writes."""
import json
import re
from pathlib import Path

import numpy as np

CAMERAS = {
    "base_0_rgb": "observation.images.head",
    "left_wrist_0_rgb": "observation.images.left_wrist",
    "right_wrist_0_rgb": "observation.images.right_wrist",
}

# R1–R5: supplied EXP-004 A manifest. R6/7: new extrapolations; verify position semantics.
PROMPTS = {
    1: "Pick up the first wire harness from the right on the rack with your right gripper and hold it.",
    2: "Find the second wire harness from the right, take it off the rack with your right gripper, and keep holding it.",
    3: "Use your right gripper to grasp the harness in slot 3 from the right, remove it from the rack, and do not release it.",
    4: "Take the fourth wire harness from the right off the rack with your right gripper and keep holding it.",
    5: "Remove the fifth wire harness from the right on the hanging rack with your right gripper and keep it in your grasp.",
    6: "Pick up the sixth wire harness from the right on the rack with your right gripper and hold it.",
    7: "Pick up the seventh wire harness from the right on the rack with your right gripper and hold it.",
}


def prompt_for(root):
    match = re.fullmatch(r"XS_step_1_\d{4}_R([1-7])_(?:base|move)_remain\d+_rot6d", Path(root).name)
    if not match:
        raise ValueError(f"Unrecognized XS Step1 directory: {root}")
    return PROMPTS[int(match[1])]


def inspect_root(root):
    """Check all frames, including episodes spanning multiple data shards."""
    import pandas as pd
    root = Path(root)
    info = json.loads((root / "meta/info.json").read_text())
    if (info["codebase_version"] != "v3.0" or info["total_tasks"] != 1
            or str(info["robot_type"]).lower() not in ("g2", "g2a")):
        raise ValueError(f"Expected single-task G2A v3.0: {root}")
    for k in ("action", "observation.state"):
        if info["features"][k]["shape"] != [20]:
            raise ValueError(f"Expected 20D {k}: {root}")
    for k in CAMERAS.values():
        if info["features"][k]["dtype"] != "video":
            raise ValueError(f"Missing camera {k}: {root}")
    task_table = pd.read_parquet(root / "meta/tasks.parquet")
    if len(task_table) != 1:
        raise ValueError(f"Expected one local task: {root}")
    if "task_index" in task_table and int(task_table["task_index"].iloc[0]) != 0:
        raise ValueError(f"Expected local task id 0: {root}")
    cols = ["index", "episode_index", "frame_index", "task_index"]
    frames = pd.concat([pd.read_parquet(p, columns=cols)
                        for p in sorted((root/"data").glob("*/*.parquet"))], ignore_index=True)
    if (len(frames) != info["total_frames"] or frames.isna().any().any()
            or not np.array_equal(frames["index"], np.arange(len(frames)))
            or set(frames.task_index) != {0}):
        raise ValueError(f"Check frame order/count and task_index: {root}")
    ep = frames.episode_index.to_numpy()
    if not np.issubdtype(ep.dtype, np.integer) or ep.min() != 0 or ep.max() != info["total_episodes"]-1:
        raise ValueError(f"Episode IDs not contiguous: {root}")
    lengths = np.bincount(ep)
    ids = np.repeat(np.arange(len(lengths)), lengths)
    starts = np.cumsum(lengths)-lengths
    fr = np.arange(len(ep)) - starts[ids]
    if (not lengths.all() or not np.array_equal(ep, ids)
            or not np.array_equal(frames.frame_index, fr)):
        raise ValueError(f"Invalid episode or frame boundaries: {root}")
    return lengths, ids, fr


def returns_for(root, allow_success=False, gamma=1.0):
    """ReCap gamma=1 SFT only. The first choice is always existing labels."""
    import pandas as pd
    root = Path(root)
    lengths, ids, frames = inspect_root(root)
    path = root / "meta/returns.parquet"
    if path.is_file():
        labels = pd.read_parquet(path, columns=["episode_index","frame_index","return"])
        labels = labels.sort_values(["episode_index","frame_index"])
        if not (np.array_equal(labels.episode_index,ids) and np.array_equal(labels.frame_index,frames)):
            raise ValueError(f"Returns do not match frames: {path}")
        values = labels["return"].to_numpy(dtype=np.float32)
        source = "existing"
    else:
        if path.is_symlink() or list(path.parent.glob("returns_*.parquet")):
            raise ValueError(f"Broken link or tagged labels: check data.tag in {root}")
        if not allow_success:
            raise FileNotFoundError(f"No {path}. Success assumption was not enabled.")
        if float(gamma) != 1.0:
            raise ValueError("Only gamma=1 is supported for in-memory labels")
        values = (frames + 1 - lengths[ids]).astype(np.float32)
        source = "success-gamma1"
    if not np.isfinite(values).all() or values.max() > 0:
        raise ValueError(f"Need finite non-positive ReCap returns: {root}")
    cuts = np.cumsum(lengths)[:-1]
    return {ep: {"return": arr} for ep, arr in enumerate(np.split(values, cuts))}, source


def repack(sample):
    # ValueDataset returns actions=None and no state. Keep all three real cameras.
    if int(sample["task_index"]) != 0:
        raise ValueError("Expected local task index 0")
    images = {key: sample[src] for key, src in CAMERAS.items()}
    return {"image": images, "image_mask": dict.fromkeys(images, True), "prompt": sample["prompt"]}
