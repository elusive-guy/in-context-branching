#!/usr/bin/env python3
"""
Multi-policy trajectory collection for in-context-branching.

Output layout:
    <output_root>/samples/<sample_set_name>/seed_<seed>/<explorer>_<expert>_k_<k>/instance_<idx>/

This layout is compatible with data.convert_pkl_to_h5 because it
recursively searches data.pkl files under seed_* directories.
"""
import argparse
import hashlib
import json
import os
import pickle
import random
import re
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from core.env import SCIPCollectEnv


SCHEMA_VERSION = "multipolicy_reward_aux_compact_v1"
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
AUX_EVAL_REWARD_VALID_COL = AUX_EVAL_COLUMNS.index("reward_valid")
AUX_EVAL_CLIP_ABS = 1.0e20
DEFAULT_POLICY_GROUPS = (
    ("pscost", "relpscost", (1, 5, 10, 15)),
    ("random", "pscost", (0, 1, 5, 10, 15)),
    ("random", "relpscost", (0, 1, 5, 10, 15)),
)

def ensure_dir(path):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def utc_now_iso():
    return datetime.now(timezone.utc).isoformat()


def write_metadata(path, metadata):
    path = Path(path)
    ensure_dir(path.parent)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=4, ensure_ascii=False, default=str)


def get_samples_dir(output_root, sample_set_name=None):
    path = Path(output_root) / "samples"
    return path / sample_set_name if sample_set_name else path


def get_benchmark_train_dir(output_root, benchmark, train_split):
    benchmark_root = Path(output_root) / "instances" / benchmark
    if benchmark == "milp-s":
        return benchmark_root / "train_instances"
    if benchmark == "milp-l":
        if train_split in ("train_extra", "extra"):
            return benchmark_root / "train_instances_extra"
        return benchmark_root / "train_instances_all"
    raise ValueError(f"Unsupported benchmark: {benchmark}")


def parse_seed_range(seeds):
    seeds = sorted(seeds)
    if not seeds:
        return "none"
    if len(seeds) == 1:
        return str(seeds[0])
    if seeds == list(range(seeds[0], seeds[-1] + 1)):
        return f"{seeds[0]}-{seeds[-1]}"
    return "-".join(str(seed) for seed in seeds)


def default_sample_set_name(instance_prefix, seeds):
    return f"{instance_prefix}_multipolicy_s{parse_seed_range(seeds)}"


def policy_dir_name(explorer, expert, k):
    return f"{explorer}_{expert}_k_{k}"


def policy_run_key(explorer, expert, k_values):
    return f"{explorer}_{expert}_k_{parse_seed_range(k_values)}"


def selected_policy_groups(args):
    if args.policy_set == "default":
        return DEFAULT_POLICY_GROUPS
    return ((args.explorer, args.expert, tuple(args.k_values)),)


def stable_int_seed(*parts):
    text = "::".join(str(part) for part in parts)
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return int(digest[:8], 16) % (2 ** 31 - 1)


def aux_evaluation_schema(aux_random_samples, compact=True):
    if not compact:
        return {
            "format": "verbose_dict_v1",
            "keys": ["pscost", "relpscost", "random"],
        }
    return {
        "format": AUX_EVAL_FORMAT,
        "rows": (
            ["pscost", "relpscost"] +
            [f"random_{idx}" for idx in range(int(aux_random_samples))]
        ),
        "columns": list(AUX_EVAL_COLUMNS),
        "dtype": "float32",
        "clip_abs": AUX_EVAL_CLIP_ABS,
        "missing_position": -1,
        "missing_value": "NaN",
        "random_seed_field": "aux_evaluations.random_seeds",
    }


def iter_aux_reward_valid(aux):
    if aux is None:
        return []
    if isinstance(aux, dict) and aux.get("format") == AUX_EVAL_FORMAT:
        data = aux.get("data")
        if data is None:
            return []
        return [bool(row[AUX_EVAL_REWARD_VALID_COL] > 0.5) for row in np.asarray(data)]

    aux_entries = [aux["pscost"], aux["relpscost"]]
    aux_entries.extend(aux["random"])
    return [entry.get("reward_valid", False) for entry in aux_entries]


def summarize_records(records):
    summary = {
        "records_total": len(records),
        "records_by_phase": {"explorer": 0, "expert": 0},
        "reward_valid_count": 0,
        "reward_invalid_count": 0,
        "aux_reward_valid_count": 0,
        "aux_reward_invalid_count": 0,
        "aux_reward_count": 0,
    }
    for record in records.values():
        phase = record.get("phase", "expert")
        summary["records_by_phase"].setdefault(phase, 0)
        summary["records_by_phase"][phase] += 1
        if record.get("reward_valid", False):
            summary["reward_valid_count"] += 1
        else:
            summary["reward_invalid_count"] += 1

        for reward_valid in iter_aux_reward_valid(record.get("aux_evaluations")):
            summary["aux_reward_count"] += 1
            if reward_valid:
                summary["aux_reward_valid_count"] += 1
            else:
                summary["aux_reward_invalid_count"] += 1
    return summary


def new_aggregate_summary():
    return {
        "records_total": 0,
        "records_by_phase": {"explorer": 0, "expert": 0},
        "reward_valid_count": 0,
        "reward_invalid_count": 0,
        "aux_reward_valid_count": 0,
        "aux_reward_invalid_count": 0,
        "aux_reward_count": 0,
    }


def add_to_aggregate_summary(aggregate_summary, summary):
    aggregate_summary["records_total"] += summary["records_total"]
    for phase, count in summary["records_by_phase"].items():
        aggregate_summary["records_by_phase"].setdefault(phase, 0)
        aggregate_summary["records_by_phase"][phase] += count
    for key in (
        "reward_valid_count",
        "reward_invalid_count",
        "aux_reward_valid_count",
        "aux_reward_invalid_count",
        "aux_reward_count",
    ):
        aggregate_summary[key] += summary[key]


def merge_collection_metadata(path, metadata, run_metadata):
    path = Path(path)
    existing_runs = []
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            existing = json.load(f)
        existing_runs = existing.get("policy_runs", [])

    run_key = run_metadata["run_key"]
    policy_runs = [run for run in existing_runs if run.get("run_key") != run_key]
    policy_runs.append(run_metadata)

    policies = sorted({
        policy_dir_name(run["explorer"], run["expert"], k)
        for run in policy_runs
        for k in run["k_values"]
    })

    metadata["policy_runs"] = policy_runs
    metadata["policies"] = policies
    metadata["updated_at"] = utc_now_iso()
    write_metadata(path, metadata)


def get_max_instance_index(base_dir):
    max_index = -1
    pattern = re.compile(r"^instance_(\d+)$")
    base_dir = Path(base_dir)
    if base_dir.exists():
        for dir_name in os.listdir(base_dir):
            match = pattern.match(dir_name)
            if match:
                idx = int(match.group(1))
                if idx > max_index:
                    max_index = idx
    return max_index


def process_instance(sample_set_name, explorer, expert, seed, k,
                     instance_path, episode_counter, output_root,
                     node_limit, time_limit, aux_random_samples,
                     max_records_per_instance, global_seed,
                     compact_aux_evaluations):
    policy_subdir = policy_dir_name(explorer, expert, k)
    collection_seed = stable_int_seed(
        global_seed,
        sample_set_name,
        policy_subdir,
        seed,
        episode_counter,
        instance_path,
    )
    instance_dir = ensure_dir(
        get_samples_dir(output_root, sample_set_name) /
        f"seed_{seed}" /
        policy_subdir /
        f"instance_{episode_counter}"
    )

    env = SCIPCollectEnv()
    exp_dict, collect_dict = env.run_episode(
        instance=instance_path,
        name=os.path.basename(instance_path).replace(".mps.gz", ""),
        explorer=explorer,
        expert=expert,
        k=k,
        state_dims={"var_dim": 25, "node_dim": 8, "mip_dim": 53},
        scip_seed=seed,
        cutoff_value=None,
        scip_limits={"node_limit": node_limit, "time_limit": time_limit},
        scip_params={
            "heuristics": False,
            "cutoff": False,
            "conflict_usesb": False,
            "probing_bounds": False,
            "checksol": False,
            "reevalage": 0,
        },
        verbose=False,
        collect_all_phases=True,
        use_reward_branching=True,
        collect_aux_evaluations=True,
        compact_aux_evaluations=compact_aux_evaluations,
        aux_random_samples=aux_random_samples,
        aux_seed=collection_seed,
        policy=policy_subdir,
        stop_after_record_count=max_records_per_instance,
        quiet=True,
    )

    sample_summary = summarize_records(collect_dict)
    with open(instance_dir / "data.pkl", "wb") as f:
        pickle.dump(collect_dict, f)
    with open(instance_dir / "info.json", "w", encoding="utf-8") as f:
        json.dump({
            "schema_version": SCHEMA_VERSION,
            "instance_name": instance_path,
            "episode_counter": episode_counter,
            "sample_counter": len(collect_dict),
            "explorer": explorer,
            "expert": expert,
            "k": k,
            "seed": seed,
            "sample_set_name": sample_set_name,
            "policy_subdir": policy_subdir,
            "layout": "seed_policy_instance",
            "aux_random_samples": aux_random_samples,
            "compact_aux_evaluations": compact_aux_evaluations,
            "aux_evaluation_schema": aux_evaluation_schema(
                aux_random_samples,
                compact=compact_aux_evaluations,
            ),
            "node_limit": node_limit,
            "time_limit": time_limit,
            "max_records_per_instance": max_records_per_instance,
            "collection_seed": collection_seed,
            **sample_summary,
        }, f, indent=4, ensure_ascii=False)
    with open(instance_dir / "exp_dict.json", "w", encoding="utf-8") as f:
        json.dump(exp_dict, f, indent=4, ensure_ascii=False)

    return {
        "episode_counter": episode_counter,
        "n_samples": len(collect_dict),
        "seed": seed,
        "explorer": explorer,
        "expert": expert,
        "k": k,
        "policy_subdir": policy_subdir,
        "summary": sample_summary,
    }


def build_parser():
    parser = argparse.ArgumentParser(description="Multi-policy trajectory collection")
    parser.add_argument("--instance_prefix", type=str, default="milp-s")
    parser.add_argument("--benchmark", type=str, default=None, choices=["milp-s", "milp-l"],
                        help="Benchmark for default instance path resolution. Defaults to instance_prefix.")
    parser.add_argument("--train_split", type=str, default="train",
                        help="For milp-l use train_extra to read instances/milp-l/train_instances_extra.")
    parser.add_argument("--sample_set_name", type=str, default=None,
                        help="Output sample set name. Default: <instance_prefix>_multipolicy_s<seed-range>.")
    parser.add_argument("--policy_set", choices=["single", "default"], default="single",
                        help="Use 'default' to submit all final policy/k groups into one worker pool.")
    parser.add_argument("--explorer", type=str, default="random",
                        help="SCIP branching rule for explorer phase: random/pscost/relpscost.")
    parser.add_argument("--expert", type=str, default="relpscost",
                        help="SCIP branching rule for expert/labels: random/pscost/relpscost.")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--k_values", type=int, nargs="+", default=[0],
                        help="Steps of explorer before expert starts.")
    parser.add_argument("--train_instances_dir", type=str, default=None,
                        help="Directory with *.mps.gz instances. Overrides benchmark/train_split defaults.")
    parser.add_argument("--output_root", type=str,
                        default="artifacts")
    parser.add_argument("--num_workers", type=int, default=12)
    parser.add_argument("--instance_max_samples", type=int, default=1000,
                        help="Max instances per (seed, k) combination.")
    parser.add_argument("--max_records_per_instance", type=int, default=None,
                        help="Optional cap on collected branch records per instance.")
    parser.add_argument("--aux_random_samples", type=int, default=3,
                        help="Number of random aux evaluations stored at every collected node.")
    parser.add_argument("--verbose_aux_evaluations", action="store_true",
                        help="Store aux evaluations as verbose dictionaries instead of compact arrays.")
    parser.add_argument("--node_limit", type=int, default=-1)
    parser.add_argument("--time_limit", type=float, default=3600.)
    parser.add_argument("--global_seed", type=int, default=42)
    return parser


if __name__ == "__main__":
    args = build_parser().parse_args()

    random.seed(args.global_seed)
    np.random.seed(args.global_seed)

    output_root = Path(args.output_root)
    benchmark = args.benchmark or args.instance_prefix
    sample_set_name = args.sample_set_name or default_sample_set_name(args.instance_prefix, args.seeds)
    compact_aux_evaluations = not args.verbose_aux_evaluations
    aux_schema = aux_evaluation_schema(args.aux_random_samples, compact=compact_aux_evaluations)

    if args.train_instances_dir:
        train_instances_dir = Path(args.train_instances_dir).expanduser().resolve()
    else:
        train_instances_dir = get_benchmark_train_dir(output_root, benchmark, args.train_split)

    sample_root = ensure_dir(get_samples_dir(output_root, sample_set_name))

    train_instances = sorted(str(p) for p in train_instances_dir.glob("*.mps.gz"))
    np.random.shuffle(train_instances)

    if not train_instances:
        print(f"ERROR: No instances found in {train_instances_dir}")
        sys.exit(1)

    policy_groups = selected_policy_groups(args)
    policy_group_metadata = [
        {
            "explorer": explorer,
            "expert": expert,
            "k_values": list(k_values),
            "run_key": policy_run_key(explorer, expert, k_values),
        }
        for explorer, expert, k_values in policy_groups
    ]
    common_metadata = {
        "schema_version": SCHEMA_VERSION,
        "sample_set_name": sample_set_name,
        "instance_prefix": args.instance_prefix,
        "benchmark": benchmark,
        "train_split": args.train_split,
        "train_instances_dir": str(train_instances_dir),
        "output_root": str(output_root),
        "layout": "samples/<sample_set_name>/seed_<seed>/<explorer>_<expert>_k_<k>/instance_<idx>",
        "policy_set": args.policy_set,
        "policy_groups": policy_group_metadata,
        "explorer": args.explorer if args.policy_set == "single" else None,
        "expert": args.expert if args.policy_set == "single" else None,
        "seeds": args.seeds,
        "k_values": args.k_values if args.policy_set == "single" else None,
        "instance_max_samples": args.instance_max_samples,
        "max_records_per_instance": args.max_records_per_instance,
        "aux_random_samples": args.aux_random_samples,
        "compact_aux_evaluations": compact_aux_evaluations,
        "aux_evaluation_schema": aux_schema,
        "node_limit": args.node_limit,
        "num_workers": args.num_workers,
        "global_seed": args.global_seed,
        "time_limit": args.time_limit,
        "scip_params": {
            "heuristics": False,
            "cutoff": False,
            "conflict_usesb": False,
            "probing_bounds": False,
            "checksol": False,
            "reevalage": 0,
        },
        "created_at": utc_now_iso(),
    }
    run_metadata_by_key = {}
    aggregate_by_key = {}
    completed_by_key = {}
    failed_by_key = {}
    for group in policy_group_metadata:
        run_metadata = {
            "run_key": group["run_key"],
            "explorer": group["explorer"],
            "expert": group["expert"],
            "k_values": group["k_values"],
            "seeds": args.seeds,
            "instance_max_samples": args.instance_max_samples,
            "max_records_per_instance": args.max_records_per_instance,
            "aux_random_samples": args.aux_random_samples,
            "compact_aux_evaluations": compact_aux_evaluations,
            "aux_evaluation_schema": aux_schema,
            "node_limit": args.node_limit,
            "time_limit": args.time_limit,
            "started_at": utc_now_iso(),
        }
        run_metadata_by_key[group["run_key"]] = run_metadata
        aggregate_by_key[group["run_key"]] = new_aggregate_summary()
        completed_by_key[group["run_key"]] = 0
        failed_by_key[group["run_key"]] = 0
        merge_collection_metadata(
            sample_root / "collection_metadata.json",
            common_metadata,
            run_metadata,
        )

    print(f"Found {len(train_instances)} instances in {train_instances_dir}")
    print(f"Policy set: {args.policy_set}")
    for group in policy_group_metadata:
        print(
            "  {explorer} -> {expert}, k={k_values}".format(
                explorer=group["explorer"],
                expert=group["expert"],
                k_values=group["k_values"],
            )
        )
    print(f"Seeds: {args.seeds}")
    print(f"Sample set: {sample_set_name}")
    print(f"Output: {sample_root}")

    with ProcessPoolExecutor(max_workers=args.num_workers) as executor:
        futures = []
        future_run_keys = {}
        pending_ranges = []

        for explorer, expert, k_values in policy_groups:
            run_key = policy_run_key(explorer, expert, k_values)
            for seed in args.seeds:
                for k in k_values:
                    policy_subdir = policy_dir_name(explorer, expert, k)
                    base_dir = sample_root / f"seed_{seed}" / policy_subdir
                    max_index = get_max_instance_index(base_dir)
                    start_index = max_index + 1
                    end_index = min(start_index + args.instance_max_samples, len(train_instances))

                    if start_index >= end_index:
                        print(f"  seed_{seed}/{policy_subdir}: already complete up to available instances")
                        continue

                    print(f"  seed_{seed}/{policy_subdir}: submitting [{start_index}:{end_index}]")
                    pending_ranges.append({
                        "explorer": explorer,
                        "expert": expert,
                        "seed": seed,
                        "k": k,
                        "run_key": run_key,
                        "start_index": start_index,
                        "end_index": end_index,
                    })

        max_pending_len = max(
            (item["end_index"] - item["start_index"] for item in pending_ranges),
            default=0,
        )
        for offset in range(max_pending_len):
            for item in pending_ranges:
                idx = item["start_index"] + offset
                if idx < item["end_index"]:
                    future = executor.submit(
                        process_instance,
                        sample_set_name=sample_set_name,
                        explorer=item["explorer"],
                        expert=item["expert"],
                        seed=item["seed"],
                        k=item["k"],
                        instance_path=train_instances[idx],
                        episode_counter=idx,
                        output_root=str(output_root),
                        node_limit=args.node_limit,
                        time_limit=args.time_limit,
                        aux_random_samples=args.aux_random_samples,
                        max_records_per_instance=args.max_records_per_instance,
                        global_seed=args.global_seed,
                        compact_aux_evaluations=compact_aux_evaluations,
                    )
                    futures.append(future)
                    future_run_keys[future] = item["run_key"]

        print(f"\nTotal tasks submitted: {len(futures)}")

        completed = 0
        failed = 0
        aggregate_summary = new_aggregate_summary()
        for future in as_completed(futures):
            run_key = future_run_keys[future]
            try:
                result = future.result()
                completed += 1
                summary = result["summary"]
                completed_by_key[run_key] += 1
                add_to_aggregate_summary(aggregate_summary, summary)
                add_to_aggregate_summary(aggregate_by_key[run_key], summary)
                print(
                    f"[{completed}/{len(futures)}] "
                    f"seed_{result['seed']}/{result['policy_subdir']}/"
                    f"instance_{result['episode_counter']}: {result['n_samples']} samples"
                )
            except Exception as e:
                failed += 1
                failed_by_key[run_key] += 1
                print(f"ERROR [{run_key}]: {e}")

    for run_key, run_metadata in run_metadata_by_key.items():
        run_metadata["completed_episodes"] = completed_by_key[run_key]
        run_metadata["failed_episodes"] = failed_by_key[run_key]
        run_metadata["finished_at"] = utc_now_iso()
        run_metadata["aggregate_summary"] = aggregate_by_key[run_key]
        merge_collection_metadata(
            sample_root / "collection_metadata.json",
            common_metadata,
            run_metadata,
        )

    print(f"\nDone! Collected {completed} episodes.")
    print("Aggregate summary:", aggregate_summary)
    if failed:
        print(f"Failed episodes: {failed}")
        sys.exit(1)
