"""
A small full-batch CIFAR-10 subset: flat images, one-hot (or +-1) targets.

    X, Y = make_cifar10_data(n=1000, classes=(0, 1, 2, 3))    # first 250 of each class
    X, Y = make_cifar10_data(n=5000, classes=(3, 5), binary=True)   # EOS-main cats vs dogs
"""

import os
import pickle

import numpy as np
import torch


DATA_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "datasets"))


def _load_cifar10_raw(root, train):
    """(images uint8 (N, 32, 32, 3), labels int64 (N,)) for a split, from the
    first that exists in root: the cifar10_<split>_cache.npz written on first
    use; an extracted cifar-10-batches-py/ folder; a torchvision download."""
    split = "train" if train else "test"
    cache = os.path.join(root, f"cifar10_{split}_cache.npz")
    if os.path.exists(cache):
        with np.load(cache) as d:
            return d["imgs"], d["labels"]
    os.makedirs(root, exist_ok=True)
    folder = os.path.join(root, "cifar-10-batches-py")
    files = [f"data_batch_{i}" for i in range(1, 6)] if train else ["test_batch"]
    if all(os.path.exists(os.path.join(folder, f)) for f in files):
        data, labels = [], []
        for f in files:
            with open(os.path.join(folder, f), "rb") as fh:
                d = pickle.load(fh, encoding="bytes")
            data.append(d[b"data"])
            labels += d[b"labels"]
        imgs = np.concatenate(data).reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
        labels = np.asarray(labels, np.int64)
    else:
        from torchvision import datasets
        ds = datasets.CIFAR10(root=root, train=train, download=True)
        imgs, labels = np.asarray(ds.data), np.asarray(ds.targets, np.int64)
    imgs = np.ascontiguousarray(imgs, dtype=np.uint8)
    np.savez(cache, imgs=imgs, labels=labels)
    return imgs, labels


def make_cifar10_data(n=1000, classes=(0, 1, 2, 3), select="prefix", standardize=True,
                      binary=False, train=True, seed=0, root=None, dtype=torch.float64):
    """A full-batch CIFAR-10 subset of n images from `classes` (relabelled
    0..len(classes)-1).

    select      : "prefix"  -> the first n // len(classes) images of each class,
                               in dataset order (exactly balanced);
                  "first"   -> the first n images of those classes in dataset order
                               (unbalanced; with all 10 classes, EOS-main's subset);
                  "shuffle" -> the first n of a seeded shuffle of those classes.
    standardize : True  -> per-channel mean / (population) std of this subset,
                           as EOS-main does;
                  False -> pixels in [0, 1].
    binary      : two classes only; Y is (n, 1) with -1 for classes[0] and +1 for
                  classes[1], EOS-main's target for binary MSE and the ce loss.
    root        : data dir, default <repo>/datasets.

    Returns X (n, 3072), images flattened channel-major (the CNN reshapes them),
    and Y (n, len(classes)) one-hot: the MSE target, and a valid class-
    probability target for cross-entropy (or (n, 1) +-1 if binary).
    """
    imgs, labels = _load_cifar10_raw(DATA_DIR if root is None else root, train)
    if select == "prefix":
        idx = np.concatenate([np.flatnonzero(labels == c)[:n // len(classes)] for c in classes])
    elif select == "first":
        idx = np.flatnonzero(np.isin(labels, classes))[:n]
    else:
        pool = np.flatnonzero(np.isin(labels, classes))
        idx = pool[np.random.default_rng(seed).permutation(len(pool))[:n]]

    X = torch.from_numpy(imgs[idx]).to(dtype).permute(0, 3, 1, 2) / 255.0
    if standardize:
        X = (X - X.mean(dim=(0, 2, 3), keepdim=True)) / X.std(dim=(0, 2, 3), keepdim=True,
                                                             unbiased=False)
    relabel = np.zeros(10, np.int64)
    relabel[list(classes)] = np.arange(len(classes))
    y = torch.from_numpy(relabel[labels[idx]])
    if binary:
        assert len(classes) == 2
        return X.reshape(len(idx), -1).contiguous(), (2 * y - 1).to(dtype).unsqueeze(1)
    Y = torch.nn.functional.one_hot(y, len(classes)).to(dtype)
    return X.reshape(len(idx), -1).contiguous(), Y
