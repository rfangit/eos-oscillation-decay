"""
Karpathy's minGPT sorting task (the sequence task of central flows), as a fixed
full-batch dataset.

A sequence of `length` digits in [0, num_digits) is followed by its sorted copy;
the model reads the concatenation minus its last token and predicts, at each of
the last `length` positions, the next token, i.e. the sorted sequence:

    digits 2 0 1 1 2 0 -> input  2 0 1 1 2 0 | 0 0 1 1 2
                          target            0 0 1 1 2 2   (positions length-1 ..)

    X, Y = make_sorting_data(n=500, length=6, num_digits=3)
    X : (n, 2 length - 1) integer tokens
    Y : (n * length, num_digits) one-hot next tokens of the sorted half, flattened
        over (sequence, position): the MSE target, and a class-probability target
        for cross-entropy. Sequence models return their logits at those positions
        flattened the same way.
"""

import itertools

import numpy as np
import torch


def make_sorting_data(n=500, length=6, num_digits=3, seed=0, dtype=torch.float64):
    """n distinct sequences, a seeded sample of all num_digits ** length (all of
    them if n is None or at least that many)."""
    total = num_digits ** length
    rng = np.random.default_rng(seed)
    if n is None or n >= total:
        seqs = np.array(list(itertools.product(range(num_digits), repeat=length)))
    else:
        codes = rng.choice(total, size=n, replace=False)
        seqs = np.stack([(codes // num_digits ** p) % num_digits
                         for p in reversed(range(length))], axis=1)
    seqs = seqs[rng.permutation(len(seqs))]
    full = np.concatenate([seqs, np.sort(seqs, axis=1)], axis=1)
    X = torch.from_numpy(full[:, :-1]).long()
    target = torch.from_numpy(full[:, length:]).reshape(-1).long()   # int32 on Windows numpy
    Y = torch.nn.functional.one_hot(target, num_digits).to(dtype)
    return X, Y
