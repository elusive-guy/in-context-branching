from typing import Dict, List

import h5py
import math
import torch
from torch.utils.data import Dataset, DataLoader, Subset

from path_config import get_output_root, get_trajectories_dir
from core.reward_processing import (
    DEFAULT_INFINITY_REWARD_THRESHOLD,
    DEFAULT_INVALID_REWARD_VALUE,
    DEFAULT_REWARD_TOKEN_CLIP,
    REWARD_TRANSFORM_RAW,
    SUPPORTED_REWARD_TRANSFORMS,
    sanitize_reward,
)

PHASE_EXPLORER = 0
PHASE_EXPERT = 1
TRANSFORMER_PREFIX_WIDTH = 11
TRANSFORMER_PREFIX_WIDTH_WITH_RAW_REWARD = 15

IDX_ACTION = 0
IDX_REWARD = 1
IDX_PHASE = 2
IDX_SOURCE_RULE = 3
IDX_REWARD_VALID = 4
IDX_REWARD_STATE = 5
IDX_EXEC_LOSS_MASK = 6
IDX_AUX_ACTION = 7
IDX_AUX_REWARD = 8
IDX_AUX_VALID = 9
IDX_AUX_SOURCE_RULE = 10
IDX_RAW_REWARD = 11
IDX_REWARD_PARENT_LOWER_BOUND = 12
IDX_AUX_RAW_REWARD = 13
IDX_AUX_PARENT_LOWER_BOUND = 14


class clip_dataset_h5(Dataset):
    def __init__(self, h5_file, max_len=None, node_dim=8, mip_dim=53, var_dim=25):
        """
        Dataset for TreeGate / CLIP-style training.

        Important:
        - if max_len is None, the full H5 dataset is visible;
        - if max_len is set, this class still exposes only the first max_len samples.
          For random train subsampling, use random_subset_if_needed(...) outside this class.
        """
        super(clip_dataset_h5, self).__init__()

        self.h5_file = h5py.File(h5_file, "r")
        schema_version = self.h5_file.attrs.get("schema_version")
        if schema_version != "collect_multipolicy_h5_v2":
            raise ValueError(
                f"Unsupported H5 schema {schema_version!r}; regenerate H5 files with convert_pkl_to_h5.py"
            )
        self.dataset = self.h5_file["dataset"]

        self.n_data = len(self.dataset)
        if max_len is not None:
            self.n_data = min(self.n_data, int(max_len))

        self.node_dim = node_dim
        self.mip_dim = mip_dim
        self.var_dim = var_dim

    def __getitem__(self, index):
        x = self.dataset[index]

        action = int(x[0])

        return [
            torch.LongTensor([action]),
            torch.FloatTensor(x[1:1 + self.node_dim]),
            torch.FloatTensor(x[1 + self.node_dim:1 + self.node_dim + self.mip_dim]),
            torch.FloatTensor(
                x[1 + self.node_dim + self.mip_dim:].reshape(-1, self.var_dim)
            ),
        ]

    def __len__(self):
        return self.n_data


def clip_collate(batch):
    actions, node_features, mip_features, cands_mats = zip(*batch)

    original_lens = [x.shape[0] for x in cands_mats]
    max_candidates = max(original_lens)

    padded_cands = torch.zeros(
        len(batch),
        max_candidates,
        25,
        dtype=torch.float32,
    )

    masks = torch.zeros(
        len(batch),
        max_candidates,
        dtype=torch.bool,
    )

    for i, (mat, length) in enumerate(zip(cands_mats, original_lens)):
        padded_cands[i, :length] = mat
        masks[i, :length] = True

    return (
        torch.hstack(actions),
        torch.cat(
            [
                torch.vstack(node_features),
                torch.vstack(mip_features),
            ],
            dim=1,
        ),
        padded_cands,
        masks,
    )


class transformer_dataset_h5(Dataset):
    def __init__(
        self,
        h5_file,
        max_seq_length=50,
        max_len=None,
        node_dim=8,
        mip_dim=53,
        var_dim=25,
        sequence_context_mode="all",
        sequence_loss_mode="expert",
        reward_transform=REWARD_TRANSFORM_RAW,
        reward_token_clip=DEFAULT_REWARD_TOKEN_CLIP,
        invalid_reward_value=DEFAULT_INVALID_REWARD_VALUE,
        clipped_reward_value=None,
        infinity_reward_threshold=DEFAULT_INFINITY_REWARD_THRESHOLD,
    ):
        """
        Dataset for sequence models: Mamba / Transformer.

        Important:
        - if max_len is None, all sequences are visible;
        - for random train subsampling, use random_subset_if_needed(...) outside this class.
        """
        super(transformer_dataset_h5, self).__init__()

        self.h5_file = h5py.File(h5_file, "r")
        schema_version = self.h5_file.attrs.get("schema_version")
        if schema_version != "collect_multipolicy_h5_v2":
            raise ValueError(
                f"Unsupported H5 schema {schema_version!r}; regenerate H5 files with convert_pkl_to_h5.py"
            )

        self.node_dim = node_dim
        self.mip_dim = mip_dim
        self.var_dim = var_dim
        self.max_seq_length = max_seq_length
        self.sequence_context_mode = sequence_context_mode
        self.sequence_loss_mode = sequence_loss_mode
        self.prefix_width = int(
            self.h5_file.attrs.get("sequence_prefix_width", TRANSFORMER_PREFIX_WIDTH)
        )
        self.has_raw_reward_fields = self.prefix_width >= TRANSFORMER_PREFIX_WIDTH_WITH_RAW_REWARD
        self.reward_transform = reward_transform
        self.reward_token_clip = reward_token_clip
        self.invalid_reward_value = invalid_reward_value
        self.clipped_reward_value = (
            reward_token_clip if clipped_reward_value is None else clipped_reward_value
        )
        self.infinity_reward_threshold = infinity_reward_threshold

        if self.sequence_context_mode not in ("all", "expert"):
            raise ValueError(f"Unsupported sequence_context_mode: {self.sequence_context_mode}")
        if self.sequence_loss_mode not in ("expert", "all"):
            raise ValueError(f"Unsupported sequence_loss_mode: {self.sequence_loss_mode}")
        if self.reward_transform not in SUPPORTED_REWARD_TRANSFORMS:
            raise ValueError(f"Unsupported reward_transform: {self.reward_transform}")
        if self.reward_transform != REWARD_TRANSFORM_RAW and not self.has_raw_reward_fields:
            raise ValueError(
                "This H5 file does not contain raw reward / parent lower bound fields. "
                "Regenerate it once with the current convert_pkl_to_h5.py, then this "
                "reward_transform can be changed without reconverting again."
            )
        if not self.has_raw_reward_fields:
            stored_clip = self.h5_file.attrs.get("reward_token_clip")
            if stored_clip is not None and float(stored_clip) != float(self.reward_token_clip):
                print(
                    "WARNING: H5 has no raw reward fields; using stored reward tokens "
                    f"from reward_token_clip={stored_clip}, ignoring requested "
                    f"reward_token_clip={self.reward_token_clip}."
                )

        self.sequence_keys = self._valid_sequence_keys()
        self.n_data = len(self.sequence_keys)
        if max_len is not None:
            self.n_data = min(self.n_data, int(max_len))

    def __len__(self):
        return self.n_data

    def _valid_sequence_keys(self):
        keys = []
        dataset = self.h5_file["dataset"]
        for key in sorted(dataset.keys(), key=lambda value: int(value.replace("seq_", ""))):
            sequence = dataset[key]
            keep = 0
            for idx in range(len(sequence)):
                x = sequence[f"arr_{idx}"]
                phase = int(x[IDX_PHASE])
                if self.sequence_context_mode == "expert" and phase != PHASE_EXPERT:
                    continue
                keep += 1
            if keep > 0:
                keys.append(key)
        return keys

    def _clean_optional_float(self, value):
        value = float(value)
        if math.isnan(value):
            return None
        return value

    def _processed_reward(self, x, value_idx, valid_idx, state_idx, raw_idx, parent_idx):
        if self.has_raw_reward_fields and len(x) > parent_idx:
            raw_reward = self._clean_optional_float(x[raw_idx])
            parent_lower_bound = self._clean_optional_float(x[parent_idx])
            processed = sanitize_reward(
                raw_reward,
                reward_valid=bool(x[valid_idx] > 0.5),
                reward_token_clip=self.reward_token_clip,
                invalid_reward_value=self.invalid_reward_value,
                clipped_reward_value=self.clipped_reward_value,
                infinity_reward_threshold=self.infinity_reward_threshold,
                reward_transform=self.reward_transform,
                parent_lower_bound=parent_lower_bound,
            )
            return (
                float(processed["value"]),
                bool(processed["valid"]),
                int(processed["state"]),
            )

        return (
            float(x[value_idx]),
            bool(x[valid_idx] > 0.5),
            int(x[state_idx]),
        )

    def __getitem__(self, index):
        sequence = self.h5_file["dataset"][self.sequence_keys[index]]

        actions = []
        rewards = []
        reward_valids = []
        reward_states = []
        phases = []
        source_rules = []
        loss_masks = []
        aux_actions = []
        aux_rewards = []
        aux_valid = []
        aux_source_rules = []
        nodes = []
        mips = []
        vars_ = []

        for i in range(len(sequence)):
            x = sequence[f"arr_{i}"]
            phase = int(x[IDX_PHASE])
            if self.sequence_context_mode == "expert" and phase != PHASE_EXPERT:
                continue
            reward_value, reward_valid, reward_state = self._processed_reward(
                x,
                IDX_REWARD,
                IDX_REWARD_VALID,
                IDX_REWARD_STATE,
                IDX_RAW_REWARD,
                IDX_REWARD_PARENT_LOWER_BOUND,
            )
            aux_reward_value, aux_reward_valid, _ = self._processed_reward(
                x,
                IDX_AUX_REWARD,
                IDX_AUX_VALID,
                IDX_REWARD_STATE,
                IDX_AUX_RAW_REWARD,
                IDX_AUX_PARENT_LOWER_BOUND,
            )

            actions.append(torch.LongTensor([int(x[IDX_ACTION])]))
            rewards.append(torch.FloatTensor([reward_value]))
            reward_valids.append(torch.BoolTensor([reward_valid]))
            reward_states.append(torch.LongTensor([reward_state]))
            phases.append(torch.LongTensor([phase]))
            source_rules.append(torch.LongTensor([int(x[IDX_SOURCE_RULE])]))
            if self.sequence_loss_mode == "all":
                loss_masks.append(torch.BoolTensor([True]))
            else:
                loss_masks.append(torch.BoolTensor([bool(x[IDX_EXEC_LOSS_MASK] > 0.5)]))
            aux_actions.append(torch.LongTensor([int(x[IDX_AUX_ACTION])]))
            aux_rewards.append(torch.FloatTensor([aux_reward_value]))
            aux_valid.append(torch.BoolTensor([aux_reward_valid]))
            aux_source_rules.append(torch.LongTensor([int(x[IDX_AUX_SOURCE_RULE])]))

            offset = self.prefix_width
            nodes.append(torch.FloatTensor(x[offset:offset + self.node_dim]))
            mips.append(
                torch.FloatTensor(
                    x[offset + self.node_dim:offset + self.node_dim + self.mip_dim]
                )
            )
            vars_.append(
                torch.FloatTensor(
                    x[offset + self.node_dim + self.mip_dim:].reshape(-1, self.var_dim)
                )
            )

        nodes = torch.stack(nodes, dim=0)
        mips = torch.stack(mips, dim=0)
        states = torch.cat((nodes, mips), dim=1)

        actions = torch.hstack(actions)
        rewards = torch.hstack(rewards)
        reward_valids = torch.hstack(reward_valids)
        reward_states = torch.hstack(reward_states)
        phases = torch.hstack(phases)
        source_rules = torch.hstack(source_rules)
        loss_masks = torch.hstack(loss_masks)
        aux_actions = torch.hstack(aux_actions)
        aux_rewards = torch.hstack(aux_rewards)
        aux_valid = torch.hstack(aux_valid)
        aux_source_rules = torch.hstack(aux_source_rules)

        max_candidate_num = max(c.shape[0] for c in vars_)
        masks = torch.zeros(len(vars_), max_candidate_num, dtype=torch.bool)

        for i, c in enumerate(vars_):
            if c.shape[0] < max_candidate_num:
                vars_[i] = torch.cat(
                    [
                        c,
                        torch.zeros(
                            max_candidate_num - c.shape[0],
                            c.shape[1],
                        ),
                    ],
                    dim=0,
                )
                masks[i, c.shape[0]:] = True

        candidate_features = torch.stack(vars_, dim=0)

        return {
            "actions": actions,
            "rewards": rewards,
            "reward_valid": reward_valids,
            "reward_states": reward_states,
            "phases": phases,
            "source_rules": source_rules,
            "loss_masks": loss_masks,
            "aux_actions": aux_actions,
            "aux_rewards": aux_rewards,
            "aux_valid": aux_valid,
            "aux_source_rules": aux_source_rules,
            "states": states,
            "candidate_features": candidate_features,
            "candidate_masks": masks,
        }


def pad_collate(batch: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    lengths = [len(item["states"]) for item in batch]
    max_len = max(lengths)

    candidate_nums = [item["candidate_features"].shape[1] for item in batch]
    max_candidate_num = max(candidate_nums)

    state_dim = batch[0]["states"].shape[1]
    var_dim = batch[0]["candidate_features"].shape[-1]

    padded_states = torch.zeros(len(batch), max_len, state_dim)
    padded_actions = torch.zeros(len(batch), max_len, dtype=torch.long)
    padded_rewards = torch.zeros(len(batch), max_len, dtype=torch.float32)
    padded_reward_valid = torch.zeros(len(batch), max_len, dtype=torch.bool)
    padded_reward_states = torch.zeros(len(batch), max_len, dtype=torch.long)
    padded_phases = torch.full((len(batch), max_len), -1, dtype=torch.long)
    padded_source_rules = torch.full((len(batch), max_len), -1, dtype=torch.long)
    padded_loss_masks = torch.zeros(len(batch), max_len, dtype=torch.bool)
    padded_aux_actions = torch.full((len(batch), max_len), -1, dtype=torch.long)
    padded_aux_rewards = torch.zeros(len(batch), max_len, dtype=torch.float32)
    padded_aux_valid = torch.zeros(len(batch), max_len, dtype=torch.bool)
    padded_aux_source_rules = torch.full((len(batch), max_len), -1, dtype=torch.long)

    masks = torch.zeros(len(batch), max_len)

    padded_candidate_features = torch.zeros(
        len(batch),
        max_len,
        max_candidate_num,
        var_dim,
    )

    padded_candidate_masks = torch.zeros(
        len(batch),
        max_len,
        max_candidate_num,
        dtype=torch.bool,
    )

    for i, item in enumerate(batch):
        seq_len = lengths[i]

        padded_states[i, :seq_len] = item["states"]
        padded_actions[i, :seq_len] = item["actions"]
        padded_rewards[i, :seq_len] = item["rewards"]
        padded_reward_valid[i, :seq_len] = item["reward_valid"]
        padded_reward_states[i, :seq_len] = item["reward_states"]
        padded_phases[i, :seq_len] = item["phases"]
        padded_source_rules[i, :seq_len] = item["source_rules"]
        padded_loss_masks[i, :seq_len] = item["loss_masks"]
        padded_aux_actions[i, :seq_len] = item["aux_actions"]
        padded_aux_rewards[i, :seq_len] = item["aux_rewards"]
        padded_aux_valid[i, :seq_len] = item["aux_valid"]
        padded_aux_source_rules[i, :seq_len] = item["aux_source_rules"]

        masks[i, :seq_len] = 1

        candidate_num = candidate_nums[i]
        padded_candidate_features[i, :seq_len, :candidate_num] = item[
            "candidate_features"
        ]
        padded_candidate_masks[i, :seq_len, :candidate_num] = item[
            "candidate_masks"
        ]

    return {
        "states": padded_states,
        "actions": padded_actions,
        "rewards": padded_rewards,
        "reward_valid": padded_reward_valid,
        "reward_states": padded_reward_states,
        "phases": padded_phases,
        "source_rules": padded_source_rules,
        "loss_masks": padded_loss_masks,
        "aux_actions": padded_aux_actions,
        "aux_rewards": padded_aux_rewards,
        "aux_valid": padded_aux_valid,
        "aux_source_rules": padded_aux_source_rules,
        "lengths": torch.tensor(lengths),
        "masks": masks.bool(),
        "candidate_features": padded_candidate_features,
        "candidate_masks": padded_candidate_masks,
    }


def random_subset_if_needed(dataset, max_samples, seed=0, name="dataset"):
    """
    Return a deterministic random subset of a dataset.

    This is used to avoid training on the prefix of an ordered H5 file.

    For example, with max_samples=10000 we select 10000 random indices
    from the full train dataset, instead of using indices 0..9999.
    """
    full_size = len(dataset)

    if max_samples is None:
        print(f"[{name}] using full dataset: {full_size} samples")
        return dataset

    max_samples = int(max_samples)

    if max_samples <= 0:
        raise ValueError(
            f"max_samples must be positive or None, got {max_samples}"
        )

    subset_size = min(full_size, max_samples)

    if subset_size == full_size:
        print(
            f"[{name}] max_samples >= dataset size; "
            f"using full dataset: {full_size} samples"
        )
        return dataset

    generator = torch.Generator()
    generator.manual_seed(int(seed))

    indices = torch.randperm(
        full_size,
        generator=generator,
    )[:subset_size].tolist()

    print(
        f"[{name}] using random subset: "
        f"{subset_size} / {full_size} samples, seed={seed}"
    )

    return Subset(dataset, indices)


def get_data_loader_clip(args):
    output_root = get_output_root(getattr(args, "output_root", None))
    h5_dir = get_trajectories_dir(output_root, args.trajectory_set_name)

    train_dataset = clip_dataset_h5(
        str(h5_dir / "clip_train.h5"),
    )

    train_dataset = random_subset_if_needed(
        train_dataset,
        args.max_clip_samples,
        seed=getattr(args, "seed", 0),
        name="clip_train",
    )

    valid_dataset = clip_dataset_h5(
        str(h5_dir / "clip_valid.h5"),
    )

    valid_dataset = random_subset_if_needed(
        valid_dataset,
        args.max_clip_samples,
        seed=getattr(args, "seed", 0) + 1,
        name="clip_valid",
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.clip_batch_size,
        shuffle=True,
        num_workers=8,
        pin_memory=True,
        persistent_workers=True,
        collate_fn=clip_collate,
    )

    valid_loader = DataLoader(
        valid_dataset,
        batch_size=args.clip_batch_size,
        shuffle=False,
        num_workers=8,
        pin_memory=True,
        persistent_workers=True,
        collate_fn=clip_collate,
    )

    return train_loader, valid_loader


def get_data_loader_transformer(args):
    output_root = get_output_root(getattr(args, "output_root", None))
    h5_dir = get_trajectories_dir(output_root, args.trajectory_set_name)

    train_dataset = transformer_dataset_h5(
        str(h5_dir / f"transformer_train_{args.max_seq_length}.h5"),
        sequence_context_mode=getattr(args, "sequence_context_mode", "all"),
        sequence_loss_mode=getattr(args, "sequence_loss_mode", "expert"),
        reward_transform=getattr(args, "reward_transform", REWARD_TRANSFORM_RAW),
        reward_token_clip=getattr(args, "reward_token_clip", DEFAULT_REWARD_TOKEN_CLIP),
        invalid_reward_value=getattr(args, "invalid_reward_value", DEFAULT_INVALID_REWARD_VALUE),
        clipped_reward_value=getattr(args, "clipped_reward_value", None),
        infinity_reward_threshold=getattr(
            args,
            "infinity_reward_threshold",
            DEFAULT_INFINITY_REWARD_THRESHOLD,
        ),
    )

    train_dataset = random_subset_if_needed(
        train_dataset,
        args.max_train_samples,
        seed=getattr(args, "seed", 0),
        name="sequence_train",
    )

    val_dataset = transformer_dataset_h5(
        str(h5_dir / f"transformer_valid_{args.max_seq_length}.h5"),
        sequence_context_mode=getattr(args, "sequence_context_mode", "all"),
        sequence_loss_mode=getattr(args, "sequence_loss_mode", "expert"),
        reward_transform=getattr(args, "reward_transform", REWARD_TRANSFORM_RAW),
        reward_token_clip=getattr(args, "reward_token_clip", DEFAULT_REWARD_TOKEN_CLIP),
        invalid_reward_value=getattr(args, "invalid_reward_value", DEFAULT_INVALID_REWARD_VALUE),
        clipped_reward_value=getattr(args, "clipped_reward_value", None),
        infinity_reward_threshold=getattr(
            args,
            "infinity_reward_threshold",
            DEFAULT_INFINITY_REWARD_THRESHOLD,
        ),
    )

    val_dataset = random_subset_if_needed(
        val_dataset,
        args.max_train_samples,
        seed=getattr(args, "seed", 0) + 1,
        name="sequence_valid",
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=pad_collate,
        num_workers=8,
        pin_memory=True,
        persistent_workers=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=pad_collate,
        num_workers=8,
        pin_memory=True,
        persistent_workers=True,
    )

    return train_loader, val_loader
