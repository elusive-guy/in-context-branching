"""Convert collect_multipolicy pickle samples to H5 v2 training files."""

import argparse
import os
import pickle
from pathlib import Path

import h5py
import numpy as np

from path_config import (
    ensure_dir,
    get_output_root,
    get_samples_dir,
    get_trajectories_dir,
    utc_now_iso,
    write_metadata,
)
from core.reward_processing import (
    DEFAULT_INFINITY_REWARD_THRESHOLD,
    DEFAULT_INVALID_REWARD_VALUE,
    DEFAULT_REWARD_TOKEN_CLIP,
    REWARD_STATE_INVALID,
    REWARD_TRANSFORM_RAW,
    SUPPORTED_REWARD_TRANSFORMS,
    sanitize_reward,
)


H5_SCHEMA_VERSION = "collect_multipolicy_h5_v2"
PHASE_TO_ID = {"explorer": 0, "expert": 1}
SOURCE_TO_ID = {"unknown": -1, "random": 0, "pscost": 1, "relpscost": 2}
AUX_EVAL_FORMAT = "compact_array_v1"
AUX_EVAL_COLUMNS = (
    "varRELpos",
    "varLPpos",
    "reward",
    "reward_valid",
    "parentlowerbound",
    "down",
    "up",
    "downvalid",
    "upvalid",
    "downinf",
    "upinf",
    "lperror",
)
AUX_ROWS = ("pscost", "relpscost")
SEQ_PREFIX_WIDTH = 15
SEQ_PREFIX_COLUMNS = (
    "varRELpos",
    "reward",
    "phase_id",
    "source_rule_id",
    "reward_valid",
    "reward_state",
    "exec_loss_mask",
    "aux_action",
    "aux_reward",
    "aux_valid",
    "aux_source_id",
    "raw_reward",
    "reward_parentlowerbound",
    "aux_raw_reward",
    "aux_parentlowerbound",
)


def collect_pkl_paths(sample_set_dir, train_seeds=None, valid_seeds=None, policy_include=None):
    sample_set_dir = Path(sample_set_dir)
    policy_filter = set(policy_include or [])

    if not sample_set_dir.exists():
        raise FileNotFoundError(f"Sample set directory does not exist: {sample_set_dir}")

    grouped_paths = {}
    for seed_dir in sorted(sample_set_dir.glob("seed_*")):
        if not seed_dir.is_dir():
            continue
        seed_text = seed_dir.name.replace("seed_", "")
        if not seed_text.isdigit():
            continue
        seed = int(seed_text)
        for data_path in sorted(seed_dir.glob("**/data.pkl")):
            policy_dir = data_path.parent.parent.name
            if policy_filter and policy_dir not in policy_filter:
                continue
            grouped_paths.setdefault(seed, []).append(data_path)

    if not grouped_paths:
        raise FileNotFoundError(
            f"No seeded sample data was detected under {sample_set_dir}"
        )

    discovered_seeds = sorted(grouped_paths)
    if train_seeds is None:
        if len(discovered_seeds) < 2:
            raise ValueError(
                "At least two seeds are required to build train/valid splits automatically"
            )
        train_seeds = discovered_seeds[:-1]
    if valid_seeds is None:
        valid_seeds = [discovered_seeds[-1]]

    train_paths = []
    for seed in train_seeds:
        train_paths.extend(grouped_paths.get(seed, []))

    valid_paths = []
    for seed in valid_seeds:
        valid_paths.extend(grouped_paths.get(seed, []))

    print(f"Discovered seeds: {discovered_seeds}")
    print(f"Train seeds: {train_seeds}, valid seeds: {valid_seeds}")
    print(f"Policy include: {sorted(policy_filter) if policy_filter else 'all'}")
    print(f"Collected {len(train_paths)} train pickle files and {len(valid_paths)} valid pickle files")

    return train_paths, valid_paths


def reward_config(args):
    return {
        "reward_transform": args.reward_transform,
        "reward_token_clip": args.reward_token_clip,
        "invalid_reward_value": args.invalid_reward_value,
        "clipped_reward_value": (
            args.reward_token_clip
            if args.clipped_reward_value is None
            else args.clipped_reward_value
        ),
        "infinity_reward_threshold": args.infinity_reward_threshold,
    }


def preprocess_reward(reward, reward_valid, args, parent_lower_bound=None):
    return sanitize_reward(
        reward,
        reward_valid=reward_valid,
        parent_lower_bound=parent_lower_bound,
        **reward_config(args),
    )


def optional_float(value):
    if value is None:
        return np.nan
    try:
        return float(value)
    except (TypeError, ValueError):
        return np.nan


def record_parent_lower_bound(record):
    return record.get("reward_parentlowerbound")


def record_source_id(record):
    return SOURCE_TO_ID.get(record.get("source_rule", "unknown"), SOURCE_TO_ID["unknown"])


def record_phase_id(record):
    return PHASE_TO_ID.get(record.get("phase", "expert"), PHASE_TO_ID["expert"])


def valid_record(record):
    return record["cands_state_mat"].shape[0] > 1


def clip_vector(record):
    return np.hstack([
        record["varRELpos"],
        record["node_state"],
        record["mip_state"],
        record["cands_state_mat"].flatten(),
    ]).astype("float32")


def aux_schema_rows(aux):
    data = np.asarray(aux.get("data", []))
    n_random = max(0, data.shape[0] - len(AUX_ROWS))
    return list(AUX_ROWS) + [f"random_{idx}" for idx in range(n_random)]


def iter_compact_aux(aux):
    if not aux or aux.get("format") != AUX_EVAL_FORMAT:
        return []

    rows = aux_schema_rows(aux)
    data = np.asarray(aux.get("data", []))
    if data.size == 0:
        return []

    col = {name: idx for idx, name in enumerate(AUX_EVAL_COLUMNS)}
    entries = []
    for idx, row in enumerate(data):
        source = rows[idx] if idx < len(rows) else "unknown"
        entries.append({
            "source": "random" if source.startswith("random_") else source,
            "source_name": source,
            "varRELpos": int(row[col["varRELpos"]]),
            "reward": float(row[col["reward"]]),
            "parentlowerbound": float(row[col["parentlowerbound"]]),
            "reward_valid": bool(row[col["reward_valid"]] > 0.5),
            "lperror": bool(row[col["lperror"]] > 0.5),
        })
    return entries


def best_aux(record, args):
    best = None
    for entry in iter_compact_aux(record.get("aux_evaluations")):
        if entry["lperror"] or not entry["reward_valid"] or entry["varRELpos"] < 0:
            continue
        if entry["varRELpos"] >= record["cands_state_mat"].shape[0]:
            continue

        reward = preprocess_reward(
            entry["reward"],
            True,
            args,
            parent_lower_bound=entry.get("parentlowerbound"),
        )
        if reward["state"] == REWARD_STATE_INVALID:
            continue
        candidate = {
            "action": entry["varRELpos"],
            "reward_value": reward["value"],
            "compare_value": reward["compare_value"],
            "raw_reward": entry["reward"],
            "parent_lower_bound": entry.get("parentlowerbound"),
            "valid": 1,
            "source_id": SOURCE_TO_ID.get(entry["source"], SOURCE_TO_ID["unknown"]),
        }
        if best is None or candidate["compare_value"] > best["compare_value"]:
            best = candidate

    if best is None:
        return {
            "action": -1,
            "reward_value": args.invalid_reward_value,
            "compare_value": np.nan,
            "raw_reward": np.nan,
            "parent_lower_bound": np.nan,
            "valid": 0,
            "source_id": SOURCE_TO_ID["unknown"],
        }
    return best


def transformer_vector(record, args):
    raw_reward = record.get("reward")
    parent_lower_bound = record_parent_lower_bound(record)
    reward = preprocess_reward(
        raw_reward,
        record.get("reward_valid", False),
        args,
        parent_lower_bound=parent_lower_bound,
    )
    aux = best_aux(record, args)
    phase_id = record_phase_id(record)
    source_id = record_source_id(record)
    exec_loss_mask = 1.0 if phase_id == PHASE_TO_ID["expert"] else 0.0

    prefix = np.asarray([
        float(record["varRELpos"]),
        float(reward["value"]),
        float(phase_id),
        float(source_id),
        1.0 if reward["valid"] else 0.0,
        float(reward["state"]),
        exec_loss_mask,
        float(aux["action"]),
        float(aux["reward_value"]),
        float(aux["valid"]),
        float(aux["source_id"]),
        optional_float(raw_reward),
        optional_float(parent_lower_bound),
        optional_float(aux["raw_reward"]),
        optional_float(aux["parent_lower_bound"]),
    ], dtype=np.float32)
    return np.hstack([
        prefix,
        record["node_state"],
        record["mip_state"],
        record["cands_state_mat"].flatten(),
    ]).astype("float32")


def split_sequences(records, args):
    sequences = []
    current = []
    for record in records:
        current.append(transformer_vector(record, args))
        if len(current) == args.max_seq_length:
            sequences.append(current)
            current = []
    if current:
        sequences.append(current)
    return sequences


def convert_clip(pkl_paths, args, split_name):
    all_data = []
    for index, pkl_path in enumerate(pkl_paths):
        with open(pkl_path, "rb") as f:
            print(f"\tProcessing {Path(pkl_path).name}, {index + 1} of {len(pkl_paths)}...")
            records = pickle.load(f)
        for record in records.values():
            if record.get("phase", "expert") != "expert":
                continue
            if valid_record(record):
                all_data.append(clip_vector(record))

    h5_path = Path(args.out_dir) / f"clip_{split_name}.h5"
    dt = h5py.special_dtype(vlen=np.dtype("float32"))
    with h5py.File(h5_path, "w") as h5_file:
        h5_file.attrs["schema_version"] = H5_SCHEMA_VERSION
        h5_file.attrs["network_mode"] = "clip"
        h5_file.attrs["expert_only"] = True
        dataset = h5_file.create_dataset("dataset", (len(all_data),), dtype=dt)
        for idx, row in enumerate(all_data):
            dataset[idx] = row

    return {"file": h5_path.name, "records": len(all_data)}


def convert_transformer(pkl_paths, args, split_name):
    all_sequences = []
    for index, pkl_path in enumerate(pkl_paths):
        with open(pkl_path, "rb") as f:
            print(f"\tProcessing {Path(pkl_path).name}, {index + 1} of {len(pkl_paths)}...")
            records = pickle.load(f)

        trajectory = [
            record
            for record in records.values()
            if valid_record(record)
        ]
        all_sequences.extend(split_sequences(trajectory, args))

    h5_path = Path(args.out_dir) / f"transformer_{split_name}_{args.max_seq_length}.h5"
    with h5py.File(h5_path, "w") as h5_file:
        h5_file.attrs["schema_version"] = H5_SCHEMA_VERSION
        h5_file.attrs["network_mode"] = "transformer"
        h5_file.attrs["max_seq_length"] = args.max_seq_length
        h5_file.attrs["sequence_prefix_width"] = SEQ_PREFIX_WIDTH
        h5_file.attrs["sequence_prefix_columns"] = str(SEQ_PREFIX_COLUMNS)
        h5_file.attrs["phase_to_id"] = str(PHASE_TO_ID)
        h5_file.attrs["source_to_id"] = str(SOURCE_TO_ID)
        for key, value in reward_config(args).items():
            h5_file.attrs[key] = value

        group = h5_file.create_group("dataset")
        for seq_idx, sequence in enumerate(all_sequences):
            seq_group = group.create_group(f"seq_{seq_idx}")
            for step_idx, arr in enumerate(sequence):
                seq_group.create_dataset(f"arr_{step_idx}", data=arr)
            seq_group.attrs["length"] = len(sequence)

    return {"file": h5_path.name, "sequences": len(all_sequences)}


def convert_files(pkl_paths, args, split_name):
    print(f"Creating {args.network_mode} H5 for {split_name}...")
    if args.network_mode == "clip":
        summary = convert_clip(pkl_paths, args, split_name)
    elif args.network_mode == "transformer":
        summary = convert_transformer(pkl_paths, args, split_name)
    else:
        raise ValueError(f"Unsupported network_mode: {args.network_mode}")
    print(f"finished {split_name}: {summary}")
    return summary


def build_parser():
    parser = argparse.ArgumentParser(description="Convert collect_multipolicy samples to H5 v2.")
    parser.add_argument("--sample_set_name", type=str, required=True)
    parser.add_argument("--trajectory_set_name", type=str, required=True)
    parser.add_argument("--network_mode", type=str, default="transformer", choices=["clip", "transformer"])
    parser.add_argument("--max_seq_length", type=int, default=50)
    parser.add_argument("--output_root", type=str, default=None)
    parser.add_argument("--train_seeds", type=int, nargs="+", default=None)
    parser.add_argument("--valid_seeds", type=int, nargs="+", default=None)
    parser.add_argument(
        "--policy_include",
        type=str,
        nargs="+",
        default=None,
        help="Optional policy directories to convert, e.g. random_relpscost_k_10.",
    )
    parser.add_argument("--reward_token_clip", type=float, default=DEFAULT_REWARD_TOKEN_CLIP)
    parser.add_argument("--invalid_reward_value", type=float, default=DEFAULT_INVALID_REWARD_VALUE)
    parser.add_argument("--clipped_reward_value", type=float, default=None)
    parser.add_argument("--infinity_reward_threshold", type=float, default=DEFAULT_INFINITY_REWARD_THRESHOLD)
    parser.add_argument(
        "--reward_transform",
        type=str,
        default=REWARD_TRANSFORM_RAW,
        choices=SUPPORTED_REWARD_TRANSFORMS,
        help="Reward preprocessing used for baked H5 reward tokens; raw fields are also stored for train-time transforms.",
    )
    return parser


if __name__ == "__main__":
    args = build_parser().parse_args()

    output_root = get_output_root(args.output_root)
    args.pkl_file_dir = str(get_samples_dir(output_root, args.sample_set_name))
    args.out_dir = str(ensure_dir(get_trajectories_dir(output_root, args.trajectory_set_name)))

    # set the NumPy random seed
    np.random.seed(0)

    train_pkl_paths, valid_pkl_paths = collect_pkl_paths(
        args.pkl_file_dir,
        train_seeds=args.train_seeds,
        valid_seeds=args.valid_seeds,
        policy_include=args.policy_include,
    )

    summaries = {
        "train": convert_files(train_pkl_paths, args, "train"),
        "valid": convert_files(valid_pkl_paths, args, "valid"),
    }

    output_files = sorted(path.name for path in Path(args.out_dir).glob("*.h5"))
    write_metadata(Path(args.out_dir) / "conversion_metadata.json", {
        "schema_version": H5_SCHEMA_VERSION,
        "trajectory_set_name": args.trajectory_set_name,
        "sample_set_name": args.sample_set_name,
        "pkl_file_dir": args.pkl_file_dir,
        "network_mode": args.network_mode,
        "max_seq_length": args.max_seq_length,
        "train_seeds": args.train_seeds,
        "valid_seeds": args.valid_seeds,
        "policy_include": args.policy_include,
        "reward_config": reward_config(args),
        "summaries": summaries,
        "output_files": output_files,
        "created_at": utc_now_iso(),
    })
