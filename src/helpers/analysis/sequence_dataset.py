"""The supervised dataset every classifier shares: windows of class codes and the next class.

Window ``i`` holds the codes of hours ``i .. i + L - 1`` and its target is the code of hour
``i + L``. Windows are split in time order, never shuffled: the first part trains, the
held-out rest is halved into validation and then test, with scikit-learn's
``train_test_split(shuffle=False)`` arithmetic (the held-out part is rounded up).
"""

import math
from dataclasses import dataclass
from enum import StrEnum

import numpy as np
import pandas as pd
from sklearn.utils.class_weight import compute_class_weight

from helpers.definitions.value_domain import CLASS_CODES, RainfallClass

# The held-out windows are halved; the later half (rounded up) is the test split.
TEST_SHARE_OF_HELD_OUT = 0.5


class Split(StrEnum):
    """The parts of the windows, in time order."""

    TRAIN = "train"
    VALIDATION = "validation"
    TEST = "test"


@dataclass(frozen=True)
class Windows:
    """Consecutive windows of class codes, their target codes and the targets' hours.

    The arrays are read-only: every classifier reads the same windows.
    """

    inputs: np.ndarray  # (windows, sequence_length) int64 codes
    targets: np.ndarray  # (windows,) int64 codes
    target_times: pd.DatetimeIndex

    def __post_init__(self) -> None:
        if not len(self.inputs) == len(self.targets) == len(self.target_times):
            raise ValueError("Windows need one target and one target time per window.")
        for name in ("inputs", "targets"):
            values = np.array(getattr(self, name), dtype=np.int64)
            values.setflags(write=False)
            object.__setattr__(self, name, values)

    def __len__(self) -> int:
        return len(self.targets)


@dataclass(frozen=True)
class SequenceDataset:
    """Train, validation and test windows, and the class weights of the training targets."""

    train: Windows
    validation: Windows
    test: Windows
    class_weights: dict[int, float]  # keyed by class code

    @property
    def sequence_length(self) -> int:
        """Hours of classes in each window."""
        return self.train.inputs.shape[1]

    @property
    def splits(self) -> dict[Split, Windows]:
        """The windows of each split, in time order."""
        return {Split.TRAIN: self.train, Split.VALIDATION: self.validation, Split.TEST: self.test}


def build_sequence_dataset(
    classes: pd.Series, sequence_length: int, held_out_fraction: float
) -> SequenceDataset:
    """Windows of the hourly classes, split in time order, with balanced class weights.

    Args:
        classes: RainfallClass of each analysed hour, in time order.
        sequence_length: Hours of classes in each window.
        held_out_fraction: Share of the windows (rounded up) held out for validation and test.

    Raises:
        ValueError: A split would be empty, or a class never occurs as a training target
            (its balanced weight would be undefined).
    """
    codes = classes.map(CLASS_CODES).to_numpy(dtype=np.int64)
    count = len(codes) - sequence_length
    if count < 1:
        raise ValueError(f"{len(codes)} hours make no window of {sequence_length} hours.")
    inputs = np.lib.stride_tricks.sliding_window_view(codes, sequence_length)[:count]
    targets = codes[sequence_length:]
    target_times = classes.index[sequence_length:]

    held_out = math.ceil(held_out_fraction * count)
    test = math.ceil(TEST_SHARE_OF_HELD_OUT * held_out)
    train_end, validation_end = count - held_out, count - test
    if min(train_end, validation_end - train_end, test) < 1:
        raise ValueError(f"{count} windows cannot fill train, validation and test splits.")

    def split(start: int, stop: int) -> Windows:
        return Windows(inputs[start:stop], targets[start:stop], target_times[start:stop])

    train = split(0, train_end)
    return SequenceDataset(
        train=train,
        validation=split(train_end, validation_end),
        test=split(validation_end, count),
        class_weights=balanced_class_weights(train.targets),
    )


def balanced_class_weights(targets: np.ndarray) -> dict[int, float]:
    """scikit-learn's balanced weights, n / (classes * count), keyed by class code."""
    codes = np.array(sorted(CLASS_CODES.values()))
    absent = [str(RainfallClass.from_code(code)) for code in codes if code not in targets]
    if absent:
        raise ValueError(f"No training target is {absent}; balanced class weights are undefined.")
    weights = compute_class_weight("balanced", classes=codes, y=targets)
    return {int(code): float(weight) for code, weight in zip(codes, weights, strict=True)}
