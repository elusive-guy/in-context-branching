#!/usr/bin/env python3
"""Evaluate built-in SCIP branching rules with article-style settings."""

import argparse
import json
import pickle
import random
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from pyscipopt import Model

from path_config import (
    ensure_dir,
    get_benchmark_cutoffs_path,
    get_benchmark_test_dir,
    get_experiment_dir,
    get_output_root,
    utc_now_iso,
    write_metadata,
)
from core.utils import init_params


SUPPORTED_RULES = ("random", "pscost", "relpscost")


def instance_name(path):
    return Path(path).name.split(".")[0]


def set_rule_priority(model, rule):
    if rule not in SUPPORTED_RULES:
        raise ValueError(f"Unsupported SCIP branching rule: {rule}")
    model.setIntParam(f"branching/{rule}/priority", 10_000_000)


def fair_nnodes(model, rule):
    try:
        return model.getFairNNodes(bytes(rule, "utf-8"))
    except Exception:
        return model.getNNodes()


def evaluate_one(seed, rule, instance_path, cutoff_value, args):
    np.random.seed(seed)
    random.seed(seed)

    name = instance_name(instance_path)
    model = Model()
    init_params(
        model,
        {"node_limit": -1, "time_limit": args.time_limit},
        {
            "heuristics": False,
            "cutoff": True,
            "conflict_usesb": False,
            "probing_bounds": False,
            "checksol": False,
            "reevalage": 0,
        },
    )
    model.setBoolParam("randomization/permutevars", True)
    model.setIntParam("randomization/permutationseed", seed)
    set_rule_priority(model, rule)

    model.readProblem(instance_path)
    model.setObjlimit(cutoff_value)

    t0 = time.time()
    t0_process = time.process_time()
    model.optimize()
    t1_process = time.process_time()
    t1 = time.time()

    result = {
        "name": name,
        "policy": rule,
        "seed": seed,
        "nnodes": model.getNNodes(),
        "fair_nnodes": fair_nnodes(model, rule),
        "nnodes_left": model.getNNodesLeft(),
        "nLP_iterations": model.getNLPIterations(),
        "max_depth": model.getMaxDepth(),
        "status": model.getStatus(),
        "gap": model.getGap(),
        "primal_bound": model.getPrimalbound(),
        "dual_bound": model.getDualbound(),
        "primaldualintegral": model.getPrimalDualIntegral(),
        "scip_solve_time": model.getSolvingTime(),
        "scip_presolve_time": model.getPresolvingTime(),
        "opt_time_process": t1_process - t0_process,
        "opt_time_wallclock": t1 - t0,
    }
    model.freeProb()

    log_dir = ensure_dir(args.logs_dir / rule)
    with open(log_dir / f"{name}_{seed}.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=4, ensure_ascii=False)

    return result


def build_parser():
    parser = argparse.ArgumentParser(
        description="Evaluate built-in SCIP random/pscost/relpscost branching rules."
    )
    parser.add_argument("--experiment_name", type=str, required=True)
    parser.add_argument("--benchmark", type=str, default="milp-s", choices=["milp-s", "milp-l"])
    parser.add_argument("--eval_split", type=str, default="test", choices=["test", "easy", "difficult"])
    parser.add_argument("--rules", nargs="+", default=list(SUPPORTED_RULES), choices=SUPPORTED_RULES)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--time_limit", type=float, default=3600.0)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--nb_eval_instances", type=int, default=100)
    parser.add_argument("--output_root", type=str, default=str(get_output_root()))
    parser.add_argument("--test_instances_dir", type=str, default=None)
    parser.add_argument("--cutoffs_path", type=str, default=None)
    return parser


def main():
    args = build_parser().parse_args()
    output_root = get_output_root(args.output_root)
    experiment_dir = ensure_dir(get_experiment_dir(output_root, args.experiment_name))
    args.logs_dir = ensure_dir(experiment_dir / "logs")

    test_instances_dir = (
        Path(args.test_instances_dir).expanduser().resolve()
        if args.test_instances_dir
        else get_benchmark_test_dir(output_root, args.benchmark, args.eval_split)
    )
    cutoffs_path = (
        Path(args.cutoffs_path).expanduser().resolve()
        if args.cutoffs_path
        else get_benchmark_cutoffs_path(output_root, args.benchmark)
    )

    instances = sorted(str(path) for path in test_instances_dir.glob("*.mps.gz"))
    instances = instances[: args.nb_eval_instances]
    if not instances:
        raise SystemExit(f"No instances found in {test_instances_dir}")

    with open(cutoffs_path, "rb") as f:
        cutoffs = pickle.load(f)

    write_metadata(
        experiment_dir / "metadata.json",
        {
            "experiment_name": args.experiment_name,
            "benchmark": args.benchmark,
            "eval_split": args.eval_split,
            "rules": args.rules,
            "seeds": args.seeds,
            "time_limit": args.time_limit,
            "num_workers": args.num_workers,
            "nb_eval_instances": args.nb_eval_instances,
            "test_instances_dir": str(test_instances_dir),
            "cutoffs_path": str(cutoffs_path),
            "settings": {
                "heuristics": False,
                "cutoff": True,
                "conflict_usesb": False,
                "probing_bounds": False,
                "checksol": False,
                "reevalage": 0,
                "randomization_permutevars": True,
            },
            "created_at": utc_now_iso(),
        },
    )

    futures = []
    with ProcessPoolExecutor(max_workers=args.num_workers) as executor:
        for rule in args.rules:
            for seed in args.seeds:
                for instance_path in instances:
                    name = instance_name(instance_path)
                    futures.append(
                        executor.submit(
                            evaluate_one,
                            seed,
                            rule,
                            instance_path,
                            cutoffs[name],
                            args,
                        )
                    )

        completed = 0
        failed = 0
        for future in as_completed(futures):
            try:
                result = future.result()
                completed += 1
                print(
                    f"[{completed}/{len(futures)}] "
                    f"{result['policy']} seed={result['seed']} "
                    f"{result['name']} nodes={result['nnodes']} "
                    f"fair={result['fair_nnodes']} time={result['opt_time_wallclock']:.3f}"
                )
            except Exception as error:
                failed += 1
                print(f"ERROR: {error}")

    print(f"completed: {completed}")
    print(f"failed: {failed}")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
