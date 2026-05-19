from typing import Dict, List

import h5py
import torch
from torch.utils.data import Dataset, DataLoader, Subset

from path_config import get_output_root, get_trajectories_dir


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
    ):
        """
        Dataset for sequence models: Mamba / Transformer.

        Important:
        - if max_len is None, all sequences are visible;
        - for random train subsampling, use random_subset_if_needed(...) outside this class.
        """
        super(transformer_dataset_h5, self).__init__()

        self.h5_file = h5py.File(h5_file, "r")

        self.node_dim = node_dim
        self.mip_dim = mip_dim
        self.var_dim = var_dim
        self.max_seq_length = max_seq_length

        self.n_data = len(self.h5_file["dataset"])
        if max_len is not None:
            self.n_data = min(self.n_data, int(max_len))

    def __len__(self):
        return self.n_data

    def __getitem__(self, index):
        sequence = self.h5_file["dataset"][f"seq_{index}"]

        actions = []
        rewards = []
        nodes = []
        mips = []
        vars_ = []

        for i in range(len(sequence)):
            x = sequence[f"arr_{i}"]

            actions.append(torch.LongTensor([int(x[0])]))
            rewards.append(torch.FloatTensor([float(x[1])]))

            nodes.append(torch.FloatTensor(x[2:2 + self.node_dim]))
            mips.append(
                torch.FloatTensor(
                    x[2 + self.node_dim:2 + self.node_dim + self.mip_dim]
                )
            )
            vars_.append(
                torch.FloatTensor(
                    x[2 + self.node_dim + self.mip_dim:].reshape(-1, self.var_dim)
                )
            )

        nodes = torch.stack(nodes, dim=0)
        mips = torch.stack(mips, dim=0)
        states = torch.cat((nodes, mips), dim=1)

        actions = torch.hstack(actions)
        rewards = torch.hstack(rewards)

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
    )

    train_dataset = random_subset_if_needed(
        train_dataset,
        args.max_train_samples,
        seed=getattr(args, "seed", 0),
        name="sequence_train",
    )

    val_dataset = transformer_dataset_h5(
        str(h5_dir / f"transformer_valid_{args.max_seq_length}.h5"),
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
