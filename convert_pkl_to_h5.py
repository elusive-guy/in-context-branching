""" Converter to transform collected pickle data files to IL inputs. """

import h5py
import numpy as np
import pickle
import argparse
import os
import glob
import torch
from sklearn.model_selection import train_test_split
from pathlib import Path
from path_config import ensure_dir, get_output_root


def _normalize_prefix_path(output_root, sample_dir_prefix):
    prefix_path = Path(sample_dir_prefix)
    if not prefix_path.is_absolute():
        prefix_path = (output_root / prefix_path).resolve()
    else:
        prefix_path = prefix_path.resolve()
    return prefix_path


def _extract_seed(sample_dir_name):
    for part in sample_dir_name.split('_'):
        if part.startswith('s') and part[1:].isdigit():
            return int(part[1:])
    return None


def collect_pkl_paths(sample_dir_prefix, train_seeds=None, valid_seeds=None):
    sample_dir_prefix = Path(sample_dir_prefix)
    samples_root = sample_dir_prefix.parent
    prefix_name = sample_dir_prefix.name

    if not samples_root.exists():
        raise FileNotFoundError(f"Samples directory does not exist: {samples_root}")

    matched_dirs = []
    for sample_dir in sorted(samples_root.iterdir()):
        if not sample_dir.is_dir():
            continue
        if not sample_dir.name.startswith(prefix_name):
            continue
        matched_dirs.append(sample_dir)

    if not matched_dirs:
        raise FileNotFoundError(
            f"No sample directories matching prefix '{prefix_name}' were found under {samples_root}"
        )

    grouped_paths = {}
    for sample_dir in matched_dirs:
        seed = _extract_seed(sample_dir.name)
        if seed is None:
            continue
        grouped_paths.setdefault(seed, [])
        grouped_paths[seed].extend(sorted(sample_dir.glob('**/data.pkl')))

    if not grouped_paths:
        raise FileNotFoundError(
            f"Matched sample directories were found, but no seed suffixes like '_s0_' were detected under {samples_root}"
        )

    discovered_seeds = sorted(grouped_paths)
    if train_seeds is None:
        if len(discovered_seeds) < 2:
            raise ValueError(
                "At least two seeds are required to build train/valid splits automatically"
            )
        train_seeds = discovered_seeds[:-1]
    if valid_seeds is None:
        valid_seeds = [discovered_seeds[-1]]

    train_paths = []
    for seed in train_seeds:
        train_paths.extend(grouped_paths.get(seed, []))

    valid_paths = []
    for seed in valid_seeds:
        valid_paths.extend(grouped_paths.get(seed, []))

    print(f"Matched sample directories: {[path.name for path in matched_dirs]}")
    print(f"Discovered seeds: {discovered_seeds}")
    print(f"Train seeds: {train_seeds}, valid seeds: {valid_seeds}")
    print(f"Collected {len(train_paths)} train pickle files and {len(valid_paths)} valid pickle files")

    return train_paths, valid_paths


def convert_files(pkl_paths, args, type):
    # create an h5 file
    print('Creating an h5 file...')
    if args.network_mode == 'clip':
        # dataset = f.create_dataset('dataset', (num_data,), dtype=dt)
        # counter = 0
        all_data = []
        for index, pkl in enumerate(pkl_paths):
            with open(pkl, 'rb') as f:
                print('\tProcessing {:s}, {:d} of {:d}...'.format(Path(pkl).name, index + 1, len(pkl_paths)))
                D = pickle.load(f)
                for idx in D:
                    if D[idx]['cands_state_mat'].shape[0] > 1:  # We only collect data with more than 1 candidate
                        # flat_vector is always [target, node, mip, grid_flattened]
                        flat_vector = np.hstack([D[idx]['varRELpos'], D[idx]['node_state'], D[idx]['mip_state'],
                                                D[idx]['cands_state_mat'].flatten()]).astype('float32')
                        # dataset[counter] = flat_vector
                        # counter += 1
                        all_data.append(flat_vector)
        train_data = all_data
        f_train = h5py.File(os.path.join(args.out_dir, '{}_{}.h5'.format(args.network_mode, type)), 'w')
        dt = h5py.special_dtype(vlen=np.dtype('float32'))
        train_dataset = f_train.create_dataset('dataset', (len(train_data),), dtype=dt)

        for i in range(len(train_data)):
            train_dataset[i] = train_data[i]

        f_train.close()

    elif args.network_mode == 'transformer':

        all_data = []
        for index, pkl in enumerate(pkl_paths):
            with open(pkl, 'rb') as f:
                print('\tProcessing {:s}, {:d} of {:d}...'.format(Path(pkl).name, index + 1, len(pkl_paths)))
                D = pickle.load(f)
                data_seq = []
                for idx in D:
                    if D[idx]['cands_state_mat'].shape[0] > 1:  # We only collect data with more than 1 candidate
                        flat_vector = np.hstack([D[idx]['varRELpos'], D[idx]['reward'], D[idx]['node_state'], D[idx]['mip_state'],
                                                D[idx]['cands_state_mat'].flatten()]).astype('float32')
                        data_seq.append(flat_vector)
                if len(data_seq) > 1 and len(data_seq) <= args.max_seq_length:
                    all_data.append(data_seq)

                elif len(data_seq) > args.max_seq_length:
                    result_sequences = []
                    total_length = len(data_seq)
                    num_subseq = (total_length + args.max_seq_length - 1) // args.max_seq_length  # 向上取整

                    for i in range(num_subseq):
                        start = i * args.max_seq_length
                        end = (i + 1) * args.max_seq_length

                        sub_data_seq = data_seq[start:end]
                        result_sequences.append(sub_data_seq)

                    all_data.extend(result_sequences)

        # train_data, valid_data = train_test_split(all_data, test_size=0.2, random_state=42)

        train_data = all_data
        f_train = h5py.File(os.path.join(args.out_dir, '{}_{}_{}.h5'.format(args.network_mode, type, args.max_seq_length)), 'w')
        # f_valid = h5py.File(os.path.join(args.out_dir, '{}_{}_{}.h5'.format(args.network_mode, "valid", args.max_seq_length)), 'w')

        train_group = f_train.create_group('dataset')
        # valid_group = f_valid.create_group('dataset')

        for i, seq in enumerate(train_data):# 为每个序列创建一个子组
            sub_group = train_group.create_group(f'seq_{i}')
            for j, arr in enumerate(seq):
                sub_group.create_dataset(f'arr_{j}', data=arr)
            sub_group.attrs['length'] = len(seq)

        f_train.close()

    print('finished!')


if __name__ == '__main__':

    parser = argparse.ArgumentParser(description='')
    parser.add_argument(
        '--pkl_file_dir',
        type=str,
        default='./samples/miplib_less'
    )

    parser.add_argument(
        '--out_dir',
        type=str,
        default='./h5_data_less/'
    )


    parser.add_argument(
        '--network_mode',
        type=str,
        default='transformer',
        help='clip or transformer'
    )

    parser.add_argument(
        '--max_seq_length',
        type=int,
        default=50,
        help='max sequence length'
    )

    parser.add_argument(
        '--output_root',
        type=str,
        default=None
    )

    parser.add_argument(
        '--train_seeds',
        type=int,
        nargs='+',
        default=None,
        help='Seeds used for the training split. By default all discovered seeds except the last one are used.'
    )

    parser.add_argument(
        '--valid_seeds',
        type=int,
        nargs='+',
        default=None,
        help='Seeds used for the validation split. By default the last discovered seed is used.'
    )

    args = parser.parse_args()

    output_root = get_output_root(args.output_root)
    args.pkl_file_dir = str(_normalize_prefix_path(output_root, args.pkl_file_dir))
    args.out_dir = str(ensure_dir((output_root / args.out_dir).resolve()) if not Path(args.out_dir).is_absolute() else ensure_dir(args.out_dir))

    # set the NumPy random seed
    np.random.seed(0)

    train_pkl_paths, valid_pkl_paths = collect_pkl_paths(
        args.pkl_file_dir,
        train_seeds=args.train_seeds,
        valid_seeds=args.valid_seeds,
    )

    convert_files(train_pkl_paths, args, "train")
    convert_files(valid_pkl_paths, args, "valid")
