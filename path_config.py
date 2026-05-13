from pathlib import Path


DEFAULT_OUTPUT_ROOT = Path("/mnt/shared_ru.ml.SZ-2_000179/mamba-branching")
DEFAULT_TRAIN_INSTANCES_DIR = DEFAULT_OUTPUT_ROOT / "milp-s" / "train_instances"
DEFAULT_TEST_INSTANCES_DIR = DEFAULT_OUTPUT_ROOT / "milp-s" / "test_instances"
DEFAULT_HARD_INSTANCES_DIR = DEFAULT_OUTPUT_ROOT / "milp-l" / "test_instances"
DEFAULT_CUTOFFS_PATH = DEFAULT_OUTPUT_ROOT / "cutoff_test.pkl"


def resolve_path(path_value):
    return Path(path_value).expanduser().resolve()


def get_output_root(path_value=None):
    return resolve_path(path_value) if path_value else DEFAULT_OUTPUT_ROOT


def get_train_instances_dir(path_value=None):
    return resolve_path(path_value) if path_value else DEFAULT_TRAIN_INSTANCES_DIR


def get_test_instances_dir(path_value=None):
    return resolve_path(path_value) if path_value else DEFAULT_TEST_INSTANCES_DIR


def get_hard_instances_dir(path_value=None):
    return resolve_path(path_value) if path_value else DEFAULT_HARD_INSTANCES_DIR


def get_cutoffs_path(path_value=None):
    return resolve_path(path_value) if path_value else DEFAULT_CUTOFFS_PATH


def ensure_dir(path):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def output_subdir(output_root, *parts):
    return get_output_root(output_root).joinpath(*parts)
