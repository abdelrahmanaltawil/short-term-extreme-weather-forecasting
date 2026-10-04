"""Test-split scores of a classifier from its predicted class codes."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix

from helpers.analysis.sequence_dataset import Windows
from helpers.definitions.value_domain import CLASS_COLUMN, TIME_INDEX, RainfallClass

# The report's rows after the classes, as scikit-learn names them.
MACRO_AVERAGE = "macro avg"
AVERAGES = (MACRO_AVERAGE, "weighted avg")


@dataclass(frozen=True)
class ClassifierEvaluation:
    """Predictions of the test windows and their scores, classes in intensity order.

    `confusion_matrix` has one row per actual class (column ``actual``) and one column per
    predicted class. `report` holds precision, recall, F1 and support per class, then the
    macro and weighted averages.
    """

    predictions: pd.DataFrame  # time, actual, predicted
    confusion_matrix: pd.DataFrame
    report: pd.DataFrame
    accuracy: float
    macro_f1: float


def evaluate(predicted_codes: np.ndarray, test: Windows) -> ClassifierEvaluation:
    """Score predicted class codes against the test targets.

    Args:
        predicted_codes: One predicted class code per test window.
        test: The test windows, whose targets are the actual codes.
    """
    predicted_codes = np.asarray(predicted_codes)
    if predicted_codes.shape != test.targets.shape:
        raise ValueError("Need exactly one predicted code per test window.")
    classes = list(RainfallClass)
    codes = [rainfall_class.code for rainfall_class in classes]
    names = [str(rainfall_class) for rainfall_class in classes]
    confusion = pd.DataFrame(
        confusion_matrix(test.targets, predicted_codes, labels=codes), columns=names
    )
    confusion.insert(0, "actual", names)
    # The averages are sums over the classes, so their last bit depends on the class order:
    # score in code order, as the published report did, and reorder the rows afterwards.
    # zero_division=0 gives the default's values for classes never predicted, without a warning.
    in_code_order = sorted(classes, key=lambda rainfall_class: rainfall_class.code)
    report = classification_report(
        test.targets,
        predicted_codes,
        labels=[rainfall_class.code for rainfall_class in in_code_order],
        target_names=[str(rainfall_class) for rainfall_class in in_code_order],
        output_dict=True,
        zero_division=0,
    )
    rows = [(name, report[name]) for name in (*names, *AVERAGES)]
    return ClassifierEvaluation(
        predictions=pd.DataFrame(
            {
                TIME_INDEX: test.target_times,
                "actual": [str(RainfallClass.from_code(code)) for code in test.targets],
                "predicted": [str(RainfallClass.from_code(code)) for code in predicted_codes],
            }
        ),
        confusion_matrix=confusion,
        report=pd.DataFrame(
            {
                CLASS_COLUMN: [name for name, _ in rows],
                "precision": [scores["precision"] for _, scores in rows],
                "recall": [scores["recall"] for _, scores in rows],
                "f1_score": [scores["f1-score"] for _, scores in rows],
                "support": [int(scores["support"]) for _, scores in rows],
            }
        ),
        accuracy=float(np.mean(predicted_codes == test.targets)),
        macro_f1=float(report[MACRO_AVERAGE]["f1-score"]),
    )
