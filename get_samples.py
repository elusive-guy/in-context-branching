import random
import pyscipopt
import torch
import torch_geometric
import numpy as np
import gzip
import pickle
from pathlib import Path

import os

from torch.utils.data import Dataset, DataLoader
import re
import json
from concurrent.futures import ProcessPoolExecutor, as_completed, ThreadPoolExecutor

import pyscipopt as scip
from env import SCIPCollectEnv
from path_config import (
    ensure_dir,
    get_benchmark_test_dir,
    get_benchmark_train_dir,
    get_output_root,
    get_samples_dir,
    utc_now_iso,
    write_metadata,
)
import copy


def get_max_instance_index(base_dir):
    max_index = -1
    pattern = re.compile(r"instance_(\d+)")

    if os.path.exists(base_dir):
        for dir_name in os.listdir(base_dir):
            match = pattern.search(dir_name)
            if match:
                current_index = int(match.group(1))
                if current_index > max_index:
                    max_index = current_index
    return max_index


def process_instance(
    sample_set_name, seed, k,
    instance_path, episode_counter, output_root
):
    """处理单个实例的并行函数"""
    # 创建文件夹
    instance_dir = ensure_dir(
        get_samples_dir(output_root, sample_set_name) /
        f"seed_{seed}" / f"k_{k}" / f"instance_{episode_counter}"
    )

    env = SCIPCollectEnv()
    exp_dict, collect_dict = env.run_episode(
        instance=instance_path,
        name=os.path.basename(instance_path).replace('.mps.gz', ''), # 实例名称
        explorer='random',
        expert='relpscost',
        k=k,
        state_dims = {
            'var_dim': 25,
            'node_dim': 8,
            'mip_dim': 53
        },
        scip_seed=seed,
        cutoff_value=None,
        scip_limits = {
            'node_limit': -1,
            'time_limit': 3600.,
        },
        scip_params={
            'heuristics': False,        # enable primal heuristics
            'cutoff': False,             # provide cutoff (value needs to be passed to the environment)
            'conflict_usesb': False,    # use SB conflict analysis
            'probing_bounds': False,    # use probing bounds identified during SB
            'checksol': False,          # check LP solutions found during strong branching with propagation
            'reevalage': 0,             # number of intermediate LPs solved to trigger reevaluation of SB value
        },
        verbose=False,                   # 是否打印
    )

    # 存入数据
    ff = open(instance_dir / "data.pkl", 'wb')
    pickle.dump(collect_dict, ff)
    ff.close()


    # 保存实例信息
    with open(instance_dir / "info.json", "w", encoding="utf-8") as f:
        json.dump({
            "instance_name": instance_path,
            "episode_counter": episode_counter,
            "seed": seed,
            "k": k,
            "sample_counter": len(collect_dict)
        }, f, indent=4)
    with open(instance_dir / "exp_dict.json", "w", encoding="utf-8") as f:
        json.dump(exp_dict, f, indent=4)

    return episode_counter, len(collect_dict)


if __name__ == '__main__':

    import argparse
    parser = argparse.ArgumentParser(description='get_dataset')
    parser.add_argument('--sample_set_name', type=str, required=True, help='Output sample set name')
    parser.add_argument('--benchmark', type=str, default='milp-s', choices=['milp-s', 'milp-l'])
    parser.add_argument('--train_split', type=str, default='train')
    parser.add_argument('--instance_max_samples',type=int, help='strong branching数据集样本数',default=25)
    parser.add_argument('--seed',type=int, help='随机数种子',default=0)
    parser.add_argument('--k',type=int, help='探索几步再收集',default=10)
    parser.add_argument('--train_instances_dir', type=str, default=None)
    parser.add_argument('--test_instances_dir', type=str, default=None)
    parser.add_argument('--output_root', type=str, default=str(get_output_root()))
    parser.add_argument('--num_workers', type=int, default=16)
    parser.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2, 3, 4])
    parser.add_argument('--k_values', type=int, nargs='+', default=[0, 1, 5, 10, 15])

    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)


    output_root = get_output_root(args.output_root)
    train_instances_dir = Path(args.train_instances_dir).expanduser().resolve() if args.train_instances_dir else get_benchmark_train_dir(output_root, args.benchmark, args.train_split)
    test_instances_dir = Path(args.test_instances_dir).expanduser().resolve() if args.test_instances_dir else get_benchmark_test_dir(output_root, args.benchmark, 'test')

    sample_root = ensure_dir(get_samples_dir(output_root, args.sample_set_name))
    write_metadata(sample_root / "collection_metadata.json", {
        "sample_set_name": args.sample_set_name,
        "benchmark": args.benchmark,
        "train_split": args.train_split,
        "train_instances_dir": str(train_instances_dir),
        "test_instances_dir": str(test_instances_dir),
        "explorer": "random",
        "expert": "relpscost",
        "seeds": args.seeds,
        "k_values": args.k_values,
        "instance_max_samples": args.instance_max_samples,
        "num_workers": args.num_workers,
        "time_limit": 3600,
        "scip_params": {
            "heuristics": False,
            "cutoff": False,
            "conflict_usesb": False,
            "probing_bounds": False,
            "checksol": False,
            "reevalage": 0,
        },
        "created_at": utc_now_iso(),
    })

    test_instances_name = [
        path.name for path in test_instances_dir.glob("*.mps.gz")
    ]


    train_instances = [
        str(path) for path in train_instances_dir.glob("*.mps.gz")
        if not (path.name in test_instances_name)
    ]

    # 打乱文件
    np.random.shuffle(train_instances)

    # 确定工作进程数
    num_workers = args.num_workers

    # 使用ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        futures = []
        results = []

        for seed in args.seeds:
            for k in args.k_values:

                # 获取最大索引
                base_dir = get_samples_dir(output_root, args.sample_set_name) / f"seed_{seed}" / f"k_{k}"
                max_index = get_max_instance_index(base_dir)
                start_index = max_index + 1
                end_index = min(start_index + args.instance_max_samples, len(train_instances))

                # 提交所有任务
                for idx, instance_path in enumerate(train_instances[start_index:end_index], start=start_index):
                    future = executor.submit(
                        process_instance,
                        sample_set_name=args.sample_set_name,
                        seed=seed,
                        k=k,
                        instance_path=instance_path,
                        episode_counter=idx,
                        output_root=str(output_root),
                    )
                    futures.append(future)

    # 处理完成的任务
    for future in as_completed(futures):
        try:
            result = future.result()
            results.append(result)
            print(f"Completed episode {result[0]} with {result[1]} samples")
        except Exception as e:
            print(f"Error processing instance: {e}")

    print(f"Parallel data generation completed. Processed {len(results)} instances.")
