from datetime import datetime, timezone
import json
from pathlib import Path


DEFAULT_OUTPUT_ROOT = Path("artifacts")
DEFAULT_INSTANCES_ROOT = DEFAULT_OUTPUT_ROOT / "instances"
DEFAULT_TRAIN_INSTANCES_DIR = DEFAULT_INSTANCES_ROOT / "milp-s" / "train_instances"
DEFAULT_TEST_INSTANCES_DIR = DEFAULT_INSTANCES_ROOT / "milp-s" / "test_instances"
DEFAULT_HARD_INSTANCES_DIR = DEFAULT_INSTANCES_ROOT / "milp-l" / "test_instances_difficult"
DEFAULT_CUTOFFS_PATH = DEFAULT_INSTANCES_ROOT / "milp-s" / "cutoff_test.pkl"


def resolve_path(path_value):
    return Path(path_value).expanduser().resolve()


def get_output_root(path_value=None):
    return resolve_path(path_value) if path_value else DEFAULT_OUTPUT_ROOT


def get_instances_root(output_root=None, path_value=None):
    return resolve_path(path_value) if path_value else get_output_root(output_root) / "instances"


def get_train_instances_dir(path_value=None):
    return resolve_path(path_value) if path_value else DEFAULT_TRAIN_INSTANCES_DIR


def get_test_instances_dir(path_value=None):
    return resolve_path(path_value) if path_value else DEFAULT_TEST_INSTANCES_DIR


def get_hard_instances_dir(path_value=None):
    return resolve_path(path_value) if path_value else DEFAULT_HARD_INSTANCES_DIR


def get_cutoffs_path(path_value=None):
    return resolve_path(path_value) if path_value else DEFAULT_CUTOFFS_PATH


def get_benchmark_train_dir(output_root=None, benchmark="milp-s", train_split="train"):
    instances_root = get_instances_root(output_root)
    benchmark_root = instances_root / benchmark
    if benchmark == "milp-s":
        return benchmark_root / "train_instances"
    if benchmark == "milp-l":
        if train_split in ("train_extra", "extra"):
            return benchmark_root / "train_instances_extra"
        return benchmark_root / "train_instances_all"
    raise ValueError(f"Unsupported benchmark: {benchmark}")


def get_benchmark_test_dir(output_root=None, benchmark="milp-s", eval_split="test"):
    instances_root = get_instances_root(output_root)
    benchmark_root = instances_root / benchmark
    if benchmark == "milp-s":
        return benchmark_root / "test_instances"
    if benchmark == "milp-l":
        if eval_split == "easy":
            return benchmark_root / "test_instances_easy"
        if eval_split == "difficult":
            return benchmark_root / "test_instances_difficult"
        return benchmark_root / "test_instances"
    raise ValueError(f"Unsupported benchmark: {benchmark}")


def get_benchmark_cutoffs_path(output_root=None, benchmark="milp-s", path_value=None):
    if path_value:
        return resolve_path(path_value)
    instances_root = get_instances_root(output_root)
    if benchmark == "milp-s":
        return instances_root / "milp-s" / "cutoff_test.pkl"
    if benchmark == "milp-l":
        return instances_root / "milp-l" / "cutoff_test.pkl"
    raise ValueError(f"Unsupported benchmark: {benchmark}")


def get_samples_dir(output_root=None, sample_set_name=None):
    path = get_output_root(output_root) / "samples"
    return path / sample_set_name if sample_set_name else path


def get_trajectories_dir(output_root=None, trajectory_set_name=None):
    path = get_output_root(output_root) / "trajectories"
    return path / trajectory_set_name if trajectory_set_name else path


def get_model_dir(output_root=None, model_name=None):
    path = get_output_root(output_root) / "models"
    return path / model_name if model_name else path


def get_experiment_dir(output_root=None, experiment_name=None):
    path = get_output_root(output_root) / "experiments"
    return path / experiment_name if experiment_name else path


def ensure_dir(path):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def output_subdir(output_root, *parts):
    return get_output_root(output_root).joinpath(*parts)


def utc_now_iso():
    return datetime.now(timezone.utc).isoformat()


def write_metadata(path, metadata):
    path = Path(path)
    ensure_dir(path.parent)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=4, ensure_ascii=False, default=str)
