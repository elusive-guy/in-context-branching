# In-Context Branching

This repository contains a pipeline for collecting SCIP branching trajectories,
converting them to H5 datasets, training TreeGate and sequence branching models,
and evaluating learned and classical branching policies on MILP benchmarks.

The current pipeline is centered on multi-policy trajectory collection with
reward and auxiliary branching evaluations. It supports MILP-S and MILP-L
instance layouts under a shared artifacts directory.

## Artifacts

An artifact subset for the in-context branching pipeline is available in the
release assets:

    https://github.com/elusive-guy/in-context-branching/releases/tag/artifacts

The artifact archive contains:

    instances/    MILP-S and MILP-L benchmark instances and cutoff files
    models/       TreeGate and sequence model checkpoints
    experiments/  Evaluation logs, metadata, and metric summaries

## Repository Layout

    collection/      Multi-policy trajectory collection scripts
    core/            SCIP environments, branchers, networks, and reward utilities
    data/            Pickle-to-H5 conversion and dataset loaders
    evaluation/      Learned-policy, classical-rule, and metric-printing scripts
    training/        TreeGate pretraining and sequence-model training entrypoint
    third_party/     Modified SCIP and PySCIPOpt forks for reward-aware branching
    path_config.py   Common artifact and benchmark path helpers

## Third-party Dependencies

This project uses modified SCIP and PySCIPOpt forks:

    third_party/scip-v601-rb
    third_party/pyscipopt-v149-rb

They provide the reward-aware branching interface used by trajectory collection,
training, and learned-policy evaluation. See `third_party/README.md` for the
description.

## Environment

The project was tested with Python 3.11, PyTorch 2.5.1+cu121, CUDA NVCC
12.1.105, mamba-ssm 2.3.0, CMake 4.3.3, GCC/G++ 11.4, and zlib 1.3.2.
Conda-level dependencies are listed in `environment.yml`; regular Python
dependencies are listed in `requirements.txt`.

The solver stack is built from the modified forks under `third_party/`. SCIP
6.0.1 is intended to be built against SoPlex 4.0.1 with shared libraries and
ZLIB support. PySCIPOpt is installed from the local fork after SCIP is built,
because its extension is compiled against the modified SCIP installation.
`mamba-ssm` 2.3.0 is installed after PyTorch and CUDA NVCC are available.

## Running the Pipeline

All commands below should be executed from the repository root. The examples use
the following variables:

    ARTIFACTS=/path/to/artifacts
    SAMPLE_SET=milp-s_multipolicy_s0-4
    TRAJ=milp-s_multipolicy_seq100
    TREEGATE_MODEL=milp-s_multipolicy_sp_treegate_init
    SEQ_MODEL=milp-s_multipolicy_exp04_all_reward_aux_from_sp_treegate_init
    EVAL_NAME=${SEQ_MODEL}_milp-s_test_evalT24

The artifacts directory is expected to contain benchmark instances, for example:

    artifacts/instances/milp-s/train_instances
    artifacts/instances/milp-s/test_instances
    artifacts/instances/milp-s/cutoff_test.pkl
    artifacts/instances/milp-l/train_instances_extra
    artifacts/instances/milp-l/test_instances_easy
    artifacts/instances/milp-l/test_instances_difficult
    artifacts/instances/milp-l/cutoff_test.pkl

### 1. Collect Multi-Policy Samples

The wrapper script runs the default multi-policy collection setup. By default it
collects MILP-S trajectories.

    ARTIFACTS=/path/to/artifacts \
    OUTPUT_ROOT="$ARTIFACTS" \
    WORKERS=32 \
    INSTANCE_MAX_SAMPLES=1000 \
    AUX_RANDOM_SAMPLES=3 \
    ./collection/run_multipolicy_collection.sh

For MILP-L extra training instances:

    ARTIFACTS=/path/to/artifacts \
    OUTPUT_ROOT="$ARTIFACTS" \
    BENCHMARK=milp-l \
    INSTANCE_PREFIX=milp-l \
    TRAIN_SPLIT=train_extra \
    WORKERS=32 \
    ./collection/run_multipolicy_collection.sh

The same collection can be launched directly:

    python -m collection.collect_multipolicy \
      --instance_prefix milp-s \
      --benchmark milp-s \
      --train_split train \
      --sample_set_name "$SAMPLE_SET" \
      --policy_set default \
      --seeds 0 1 2 3 4 \
      --output_root "$ARTIFACTS" \
      --num_workers 32 \
      --instance_max_samples 1000 \
      --aux_random_samples 3 \
      --time_limit 3600

Collected samples are written to:

    $ARTIFACTS/samples/$SAMPLE_SET

### 2. Convert Samples to H5

TreeGate pretraining and sequence training use different H5 files. Convert both
network modes into the same trajectory set.

    python -m data.convert_pkl_to_h5 \
      --sample_set_name "$SAMPLE_SET" \
      --trajectory_set_name "$TRAJ" \
      --network_mode clip \
      --output_root "$ARTIFACTS"

    python -m data.convert_pkl_to_h5 \
      --sample_set_name "$SAMPLE_SET" \
      --trajectory_set_name "$TRAJ" \
      --network_mode transformer \
      --max_seq_length 100 \
      --reward_transform parent_lb_norm \
      --output_root "$ARTIFACTS"

The converted files are written to:

    $ARTIFACTS/trajectories/$TRAJ

### 3. Pretrain TreeGate

Train the TreeGate initialization model from the clip H5 files.

    python -m training.main \
      --model_name "$TREEGATE_MODEL" \
      --trajectory_set_name "$TRAJ" \
      --instance_name milp-s \
      --is_clip \
      --max_seq_length 100 \
      --clip_num_epochs 50 \
      --clip_batch_size 32 \
      --output_root "$ARTIFACTS"

The checkpoint is written to:

    $ARTIFACTS/models/$TREEGATE_MODEL/treegate_pretrain

### 4. Train a Sequence Branching Model

Train a Mamba sequence model initialized from the TreeGate checkpoint.

    python -m training.main \
      --model_name "$SEQ_MODEL" \
      --parent_model_name "$TREEGATE_MODEL" \
      --trajectory_set_name "$TRAJ" \
      --instance_name milp-s \
      --seq_name mamba \
      --max_seq_length 100 \
      --num_epochs 100 \
      --batch_size 32 \
      --clip_num_epochs 50 \
      --lr 1e-3 \
      --max_train_samples 10000 \
      --sequence_context_mode all \
      --sequence_loss_mode expert \
      --use_aux_loss \
      --lambda_aux 1.0 \
      --reward_transform parent_lb_norm \
      --output_root "$ARTIFACTS"

For no-reward experiments, add:

    --no_reward

For action loss on all collected phases, use:

    --sequence_loss_mode all

### 5. Evaluate a Learned Policy

Run evaluation on the MILP-S test split:

    python -m evaluation.evaluate_all \
      --model_name "$SEQ_MODEL" \
      --experiment_name "$EVAL_NAME" \
      --benchmark milp-s \
      --eval_split test \
      --gpu_id 0 \
      --llm_name mamba \
      --is_use_llm \
      --is_finetune_clip \
      --is_init \
      --sequence_epoch 99 \
      --finetuned_treegate_epoch 99 \
      --time_limit 3600 \
      --max_seq_len 73 \
      --max_embed_ids 100 \
      --relpscost_times 1 \
      --num_workers 8 \
      --inference_reward_eval_mode active \
      --reward_transform parent_lb_norm \
      --output_root "$ARTIFACTS"

For MILP-L, run the easy and difficult splits separately:

    python -m evaluation.evaluate_all \
      --model_name "$SEQ_MODEL" \
      --experiment_name "${SEQ_MODEL}_milp-l_easy_evalT24" \
      --benchmark milp-l \
      --eval_split easy \
      --gpu_id 0 \
      --llm_name mamba \
      --is_use_llm \
      --is_finetune_clip \
      --is_init \
      --sequence_epoch 99 \
      --finetuned_treegate_epoch 99 \
      --time_limit 3600 \
      --max_seq_len 73 \
      --max_embed_ids 100 \
      --relpscost_times 1 \
      --num_workers 8 \
      --inference_reward_eval_mode active \
      --reward_transform parent_lb_norm \
      --output_root "$ARTIFACTS"

### 6. Print Evaluation Metrics

Aggregate per-run JSON logs into a metrics summary:

    python -m evaluation.evaluate_print \
      --experiment_name "$EVAL_NAME" \
      --method_name mamba \
      --time_field opt_time_wallclock \
      --output_root "$ARTIFACTS"

The script writes:

    $ARTIFACTS/experiments/$EVAL_NAME/metrics/summary.txt
    $ARTIFACTS/experiments/$EVAL_NAME/metrics/summary.json

### 7. Evaluate Classical Branching Rules

Classical rules should usually be evaluated one rule per experiment so that
`evaluate_print` writes one summary per method.

    python -m evaluation.evaluate_classical_rules \
      --experiment_name classical_relpscost_milp_s \
      --benchmark milp-s \
      --eval_split test \
      --rules relpscost \
      --seeds 0 1 2 3 4 \
      --num_workers 8 \
      --time_limit 3600 \
      --output_root "$ARTIFACTS"

    python -m evaluation.evaluate_print \
      --experiment_name classical_relpscost_milp_s \
      --method_name relpscost \
      --time_field opt_time_wallclock \
      --output_root "$ARTIFACTS"

## Guide to Important Options

`--policy_set default` in `collection.collect_multipolicy` collects the final
multi-policy set:

    pscost -> relpscost, k = 1, 5, 10, 15
    random -> pscost,   k = 0, 1, 5, 10, 15
    random -> relpscost,k = 0, 1, 5, 10, 15

`--policy_set single` lets you collect one explorer/expert pair:

    python -m collection.collect_multipolicy \
      --policy_set single \
      --explorer random \
      --expert relpscost \
      --k_values 10 \
      --sample_set_name milp-s_random_relpscost_k10 \
      --output_root "$ARTIFACTS"

`--sequence_context_mode` controls which records are visible in the sequence:

    all     use explorer and expert records
    expert  use expert records only

`--sequence_loss_mode` controls where imitation loss is applied:

    expert  compute action loss only on expert records
    all     compute action loss on all records

`--use_aux_loss` adds an auxiliary action loss when an auxiliary rule produces a
better valid reward than the executed action.

`--reward_transform` controls reward preprocessing. Common values are:

    raw
    parent_lb_norm

`--inference_reward_eval_mode` controls how rewards are computed during learned
policy evaluation:

    active      compute reward through the active SCIP branching path
    persistent  use persistent reward probing
    isolated    use isolated reward probing
