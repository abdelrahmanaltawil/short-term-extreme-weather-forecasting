"""The random-forest next-hour classifier, which reads each window's codes as numbers."""

from sklearn.ensemble import RandomForestClassifier

from helpers.analysis.sequence_dataset import SequenceDataset


def train_random_forest(
    dataset: SequenceDataset, n_estimators: int, random_state: int
) -> RandomForestClassifier:
    """A class-balanced forest fitted on the training windows (validation windows unused)."""
    forest = RandomForestClassifier(
        n_estimators=n_estimators, class_weight="balanced", random_state=random_state
    )
    return forest.fit(dataset.train.inputs, dataset.train.targets)
