"""From the RLinf repository root, after applying xs_g2.patch. No training."""
import argparse
import inspect
import os
from pathlib import Path
import sys

os.environ.update(HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1")
sys.path.insert(0, str(Path.cwd()))
import yaml

CONFIG = Path("examples/offline_rl/config/recap_value_model_sft.yaml")


def scan(cfg, allow, xs):
    data = cfg["data"]
    if (data.get("tag") is not None or float(data["gamma"]) != 1.
            or not data["normalize_to_minus_one_zero"] or data.get("eval_data_paths")):
        raise ValueError("Expected gamma=1, tag=null, normalization to [-1,0], no eval paths")
    missing, items, lows, total = [], [], [], 0
    for entry in data["train_data_paths"]:
        if entry.get("type") != "sft":
            raise ValueError("Only SFT demonstrations supported")
        root = Path(data["data_root"]) / entry["dataset_path"]
        msg = xs.prompt_for(root)
        if not (root/"meta/returns.parquet").is_file() and not allow:
            lens, _, _ = xs.inspect_root(root)
            print(root.name, len(lens), "episodes | NO LABELS |", msg)
            missing.append(root.name)
            continue
        side, source = xs.returns_for(root, allow, 1.)
        lo = min(float(x["return"].min()) for x in side.values())
        lows.append(lo)
        total += len(side)
        entry["robot_type"] = "g2" if source == "existing" else "g2_sft_success"
        items.append((root, entry["robot_type"], msg))
        print(root.name, len(side), "episodes |", source, lo, "|", msg)
    if missing:
        raise SystemExit(f"{len(missing)} missing return files. No config written. Verify success status first.")
    if not lows or min(lows) >= 0:
        raise ValueError("Invalid global return range")
    data.update(return_min=min(lows),return_max=0.,action_dim=20,include_state=False)
    # ValueModel consumes images and text, no action head inputs are passed by ValueDataset.
    print("Datasets:",len(items),"Episodes:", total, "Global range:",min(lows),0.)
    return items


def check(cfg, items, xs, v):
    from rlinf.models.embodiment.value_model.recap.data_collator import ValueDataCollator
    from rlinf.models.embodiment.value_model.recap.processing import ValueProcessor
    import torch
    model = cfg["actor"]["model"]
    processor = ValueProcessor(max_token_len=200, tokenizer_name_or_path=model["tokenizer_path"],
                               do_augment=False)
    collate = ValueDataCollator(processor=processor, max_length=200, train=False)
    for root, robot, expected in items:
        ds = v.ValueDataset(dataset_path=str(root), robot_type=robot, model_type="pi05",
                            action_dim=20, action_horizon=10, gamma=1.,
                            return_min=cfg["data"]["return_min"], return_max=0.)
        samples = [ds[0], ds[len(ds)-1]]
        for sample in samples:
            if (sample["prompt"] != expected or set(sample["images"]) != set(xs.CAMERAS)
                    or not -1 <= sample["target_values"] <= 0):
                raise ValueError(f"Bad sample: {root}")
        batch = collate(samples)
        obs = batch["observation"]
        for name in xs.CAMERAS:
            if (not obs["image_masks"][name].all() or obs["images"][name].shape[:2] != (2,3)
                    or not torch.isfinite(obs["images"][name]).all()):
                raise ValueError(f"Check camera {name}: {root}")
        if not obs["tokenized_prompt_mask"].any(dim=1).all():
            raise ValueError(f"Empty prompt tokens: {root}")
        print("PASS", root.name, "first+last, 3 views, prompt, tokens, target_values")
        del ds


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assume-missing-success",action="store_true",
                   help="Confirm all demos without return files succeeded; compute gamma=1 labels in memory")
    p.add_argument("--write", action="store_true",help="Write new config only after first+last frame checks")
    p.add_argument("--preview", action="store_true",
                   help="Save first episode head-camera previews under the RLinf root. No labels required.")
    a=p.parse_args()
    if a.preview and a.write:
        p.error("--preview and --write are separate modes")
    from rlinf.data.datasets.recap import xs_g2 as xs, value_dataset as v
    from lerobot.datasets.lerobot_dataset import CODEBASE_VERSION, LeRobotDataset
    print(sys.executable, CODEBASE_VERSION, inspect.getfile(v.LeRobotDataset))
    if CODEBASE_VERSION != "v3.0" or v.LeRobotDataset is not LeRobotDataset:
        raise RuntimeError("Wrong reader in RLinf")
    cfg = yaml.safe_load(CONFIG.read_text())
    first = Path(cfg["data"]["data_root"])/cfg["data"]["train_data_paths"][0]["dataset_path"]
    import pandas as pd
    df = pd.read_parquet(first/"meta/tasks.parquet")
    print("First task columns:",list(df.columns),"index:",df.index.name,"first row:",df.head(1).to_string())
    import av
    import torchvision
    from torchvision.io import VideoReader
    print("XS decoder: pyav", av.__version__, "torchvision", torchvision.__version__)
    if a.preview:
        import tempfile
        from torchvision.utils import save_image
        out = Path(tempfile.mkdtemp(prefix="xs_preview_", dir=Path.cwd()))
        print("Preview directory:", out, flush=True)
        for entry in cfg["data"]["train_data_paths"]:
            root = Path(cfg["data"]["data_root"]) / entry["dataset_path"]
            base = LeRobotDataset(root.name, root=root, download_videos=False, video_backend="pyav")
            length = int(base.meta.episodes[0]["length"])
            rows = [base[i] for i in (0, length//2, length-1)]
            if not all(int(row["episode_index"]) == 0 for row in rows):
                raise ValueError(f"Unexpected episode range: {root}")
            views = [row["observation.images.head"] for row in rows]
            save_image(views, str(out / (root.name + ".jpg")), nrow=3)
            print(root.name, "original:", repr(rows[0]["task"]), "proposed:", xs.prompt_for(root), flush=True)
            del base, rows, views
        return
    if not a.write:
        base = LeRobotDataset(first.name, root=first, download_videos=False, video_backend="pyav")
        sample = base[0]
        imgs = xs.repack({**sample, "prompt": xs.prompt_for(first)})
        print("LeRobot raw task:", sample.get("task"), "=> XS prompt:", imgs["prompt"])
        print("Decoded:", {k:tuple(v.shape) for k,v in imgs["image"].items()})
        del base
    items = scan(cfg, a.assume_missing_success, xs)
    if a.write:
        path = CONFIG.with_name("recap_xs_g2.yaml")
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"Not overwriting {path}. Move it aside before rebuilding.")
        check(cfg,items,xs,v)
        with path.open("x") as f:
            yaml.safe_dump(cfg,f,sort_keys=False,allow_unicode=True)
        print("New config:",path)
    else:
        print("Checked metadata and returns only. Use --write for video and collator checks.")


if __name__ == "__main__":
    main()
