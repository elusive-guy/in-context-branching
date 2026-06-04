import argparse
import contextlib
import io
import json
from pathlib import Path
from scipy.stats.mstats import gmean
import numpy as np
import pickle as pkl
from path_config import ensure_dir, get_experiment_dir, get_output_root


parser = argparse.ArgumentParser()
parser.add_argument('--experiment_name', type=str, required=True)
parser.add_argument('--method_name', type=str, required=True)
parser.add_argument('--output_root', type=str, default=str(get_output_root()))
parser.add_argument(
    '--time_field',
    type=str,
    default='opt_time_wallclock',
    choices=['opt_time_wallclock', 'opt_time_process', 'scip_solve_time'],
    help='Per-run time field used for solving-time summaries.'
)
args = parser.parse_args()

output_root = get_output_root(args.output_root)
experiment_dir = get_experiment_dir(output_root, args.experiment_name)
logs_path = experiment_dir / "logs"
metrics_dir = ensure_dir(experiment_dir / "metrics")
method_name = args.method_name


def _safe_gmean(values):
    values = [value for value in values if value is not None]
    if not values:
        return None
    return float(gmean(values))


def _print_and_capture(lines, text):
    print(text)
    lines.append(text)


def _time_value(data, time_field):
    if time_field in data:
        return data[time_field]
    if "opt_time_process" in data:
        return data["opt_time_process"]
    return data["scip_solve_time"]


summary_lines = []
all_fair_nnodes_list = []
all_pd_integral_list = []
all_nnodes_list = []
all_time_list = []
all_gap_list = []
by_seed = {}
num_failed = 0

_print_and_capture(summary_lines, f"time_field: {args.time_field}")
_print_and_capture(summary_lines, "")

for seed in range(5):
    info_seed_list = [
        str(path) for path in Path(
            logs_path / method_name
        ).glob(f'*_{seed}.json')
    ]

    data_list = []
    for info in info_seed_list:
        try:
            with open(info, 'r') as f:
                data = json.load(f)
            data_list.append(data)
            _print_and_capture(summary_lines, f"name: {data['name']} seed:{data['seed']} fair_nnodes:{data['fair_nnodes']} time:{_time_value(data, args.time_field)}")
        except Exception as error:
            num_failed += 1
            _print_and_capture(summary_lines, f"failed to read {info}: {error}")

    fair_nnodes_list = []
    pd_integral_list = []
    nnodes_list = []
    time_list = []
    gap_list = []
    for data in data_list:
        fair_nnodes_list.append(data['fair_nnodes'])
        pd_integral_list.append(data['primaldualintegral'])
        nnodes_list.append(data['nnodes'])
        time_list.append(_time_value(data, args.time_field))
        gap_list.append(data['gap'])

    all_fair_nnodes_list.extend(fair_nnodes_list)
    all_pd_integral_list.extend(pd_integral_list)
    all_nnodes_list.extend(nnodes_list)
    all_time_list.extend(time_list)
    all_gap_list.extend(gap_list)

    by_seed[str(seed)] = {
        "instance_num": len(fair_nnodes_list),
        "nnodes_gmean": _safe_gmean(nnodes_list),
        "fair_nnodes_gmean": _safe_gmean(fair_nnodes_list),
        "primaldualintegral_gmean": _safe_gmean(pd_integral_list),
        "time_gmean": _safe_gmean(time_list),
    }

    _print_and_capture(summary_lines, "")
    _print_and_capture(summary_lines, f"instance num: {len(fair_nnodes_list)}")
    _print_and_capture(summary_lines, f"seed:{seed} gmean nnodes: {by_seed[str(seed)]['nnodes_gmean']} fair_nnodes: {by_seed[str(seed)]['fair_nnodes_gmean']} pd integral: {by_seed[str(seed)]['primaldualintegral_gmean']} time: {by_seed[str(seed)]['time_gmean']}")
    _print_and_capture(summary_lines, "")

summary = {
    "experiment_name": args.experiment_name,
    "method_name": method_name,
    "time_field": args.time_field,
    "overall": {
        "nnodes_gmean": _safe_gmean(all_nnodes_list),
        "fair_nnodes_gmean": _safe_gmean(all_fair_nnodes_list),
        "primaldualintegral_gmean": _safe_gmean(all_pd_integral_list),
        "time_gmean": _safe_gmean(all_time_list),
        "time_shifted_gmean": float(gmean([t + 1 for t in all_time_list]) - 1) if all_time_list else None,
        "time_mean": float(np.mean(all_time_list)) if all_time_list else None,
        "gap_gmean": _safe_gmean(all_gap_list),
    },
    "by_seed": by_seed,
    "num_runs": len(all_time_list),
    "num_failed": num_failed,
}

_print_and_capture(summary_lines, f"Overall nnodes: {summary['overall']['nnodes_gmean'] :.2f}" if summary['overall']['nnodes_gmean'] is not None else "Overall nnodes: None")
_print_and_capture(summary_lines, f"Overall fair_nnodes: {summary['overall']['fair_nnodes_gmean'] :.2f}" if summary['overall']['fair_nnodes_gmean'] is not None else "Overall fair_nnodes: None")
_print_and_capture(summary_lines, f"Overall pd integral: {summary['overall']['primaldualintegral_gmean'] :.2f}" if summary['overall']['primaldualintegral_gmean'] is not None else "Overall pd integral: None")
_print_and_capture(summary_lines, f"Overall time: {summary['overall']['time_gmean'] :.2f}" if summary['overall']['time_gmean'] is not None else "Overall time: None")
_print_and_capture(summary_lines, f"Overall 1-shift time: {summary['overall']['time_shifted_gmean'] :.2f}" if summary['overall']['time_shifted_gmean'] is not None else "Overall 1-shift time: None")
_print_and_capture(summary_lines, f"Mean time: {summary['overall']['time_mean'] :.2f}" if summary['overall']['time_mean'] is not None else "Mean time: None")
_print_and_capture(summary_lines, f"Overall gap: {summary['overall']['gap_gmean'] :.2f}" if summary['overall']['gap_gmean'] is not None else "Overall gap: None")

with open(metrics_dir / "summary.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=4, ensure_ascii=False)
with open(metrics_dir / "summary.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(summary_lines))
