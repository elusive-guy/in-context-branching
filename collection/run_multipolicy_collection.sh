#!/bin/bash
# Run multi-policy trajectory collection in the new artifacts/samples layout.
# By default, this collects MILP-S. For MILP-L extra, use:
#   BENCHMARK=milp-l INSTANCE_PREFIX=milp-l TRAIN_SPLIT=train_extra bash collection/run_multipolicy_collection.sh

set -euo pipefail

WORKSPACE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
MODULE="${MODULE:-collection.collect_multipolicy}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${WORKSPACE_DIR}/artifacts}"

BENCHMARK="${BENCHMARK:-milp-s}"
INSTANCE_PREFIX="${INSTANCE_PREFIX:-${BENCHMARK}}"
TRAIN_SPLIT="${TRAIN_SPLIT:-train}"
TRAIN_INSTANCES_DIR="${TRAIN_INSTANCES_DIR:-}"
SAMPLE_SET_NAME="${SAMPLE_SET_NAME:-${INSTANCE_PREFIX}_multipolicy_s0-4}"
POLICY_SET="${POLICY_SET:-default}"
LOG_DIR="${LOG_DIR:-${OUTPUT_ROOT}/logs/collect_multipolicy/${SAMPLE_SET_NAME}}"
RUN_ID="${RUN_ID:-$(hostname -s)_$(date -u +%Y%m%dT%H%M%SZ)_$$}"

SEEDS="${SEEDS:-0 1 2 3 4}"
WORKERS="${WORKERS:-32}"
INSTANCE_MAX_SAMPLES="${INSTANCE_MAX_SAMPLES:-1000}"
MAX_RECORDS_PER_INSTANCE="${MAX_RECORDS_PER_INSTANCE:-}"
AUX_RANDOM_SAMPLES="${AUX_RANDOM_SAMPLES:-3}"
NODE_LIMIT="${NODE_LIMIT:--1}"
TIME_LIMIT="${TIME_LIMIT:-3600}"
GLOBAL_SEED="${GLOBAL_SEED:-42}"

mkdir -p "${LOG_DIR}"

common_args=(
  --instance_prefix "${INSTANCE_PREFIX}"
  --benchmark "${BENCHMARK}"
  --train_split "${TRAIN_SPLIT}"
  --sample_set_name "${SAMPLE_SET_NAME}"
  --policy_set "${POLICY_SET}"
  --seeds ${SEEDS}
  --output_root "${OUTPUT_ROOT}"
  --num_workers "${WORKERS}"
  --instance_max_samples "${INSTANCE_MAX_SAMPLES}"
  --aux_random_samples "${AUX_RANDOM_SAMPLES}"
  --node_limit "${NODE_LIMIT}"
  --time_limit "${TIME_LIMIT}"
  --global_seed "${GLOBAL_SEED}"
)

if [[ -n "${TRAIN_INSTANCES_DIR}" ]]; then
  common_args+=(--train_instances_dir "${TRAIN_INSTANCES_DIR}")
fi
if [[ -n "${MAX_RECORDS_PER_INSTANCE}" ]]; then
  common_args+=(--max_records_per_instance "${MAX_RECORDS_PER_INSTANCE}")
fi

echo "=== Starting multi-policy collection ==="
echo "Workspace: ${WORKSPACE_DIR}"
echo "Output root: ${OUTPUT_ROOT}"
echo "Sample set: ${SAMPLE_SET_NAME}"
echo "Benchmark: ${BENCHMARK}, train split: ${TRAIN_SPLIT}"
echo "Policy set: ${POLICY_SET}"
echo "Run id: ${RUN_ID}"
echo "Logs: ${LOG_DIR}"
echo ""

log_file="${LOG_DIR}/${SAMPLE_SET_NAME}_${POLICY_SET}_${RUN_ID}.log"
cd "${WORKSPACE_DIR}"
"${PYTHON_BIN}" -m "${MODULE}" "${common_args[@]}" > "${log_file}" 2>&1
echo "Log: ${log_file}"

echo ""
echo "=== All jobs completed ==="
echo "Samples saved in: ${OUTPUT_ROOT}/samples/${SAMPLE_SET_NAME}"
echo "Logs saved in: ${LOG_DIR}"
