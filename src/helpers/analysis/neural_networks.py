"""The LSTM and CNN next-hour classifiers: seeding, architectures, training and prediction.

The architectures are the published ones (LSTM: 3Sigma-STR, IEEE RTSI 2025; CNN: the
multivariate project). Their sizes were never parameters of the notebooks, so they are
constants here; the configuration holds what the notebooks took as arguments.
"""

import logging

import keras
import numpy as np
import pandas as pd
import tensorflow as tf

from helpers.analysis.sequence_dataset import SequenceDataset, Windows
from helpers.definitions.value_domain import RainfallClass

# Each class code is embedded as a single learned number before the recurrent layers.
EMBEDDING_DIM = 1
LSTM_UNITS = 50
LSTM_DROPOUT = 0.2
CNN_FILTERS = 64
CNN_KERNEL_SIZE = 3
CNN_DENSE_UNITS = 64
CNN_DROPOUT = 0.3
OPTIMIZER = "adam"
LOSS = "categorical_crossentropy"  # on one-hot targets
# Tracked every epoch; the history reports them as precision, recall and val_ variants.
METRICS = ("precision", "recall")

log = logging.getLogger("workflow.training")


def make_deterministic(random_state: int) -> None:
    """Seed Python, NumPy and TensorFlow and make TensorFlow ops deterministic.

    Called right before a network is built, so its initial weights, batch shuffling and
    dropout masks repeat from run to run.
    """
    tf.config.experimental.enable_op_determinism()
    keras.utils.set_random_seed(random_state)


def build_lstm(sequence_length: int) -> keras.Model:
    """Embedding, two stacked LSTM layers with dropout, and a softmax over the classes."""
    return keras.Sequential(
        [
            keras.Input(shape=(sequence_length,)),
            keras.layers.Embedding(input_dim=len(RainfallClass), output_dim=EMBEDDING_DIM),
            keras.layers.LSTM(LSTM_UNITS, return_sequences=True),
            keras.layers.Dropout(LSTM_DROPOUT),
            keras.layers.LSTM(LSTM_UNITS),
            keras.layers.Dropout(LSTM_DROPOUT),
            keras.layers.Dense(len(RainfallClass), activation="softmax"),
        ]
    )


def build_cnn(sequence_length: int) -> keras.Model:
    """Two 1-D convolutions over the codes read as numbers, global max pooling, dense layers.

    The codes enter as one channel; the reshape adds that channel axis, so both networks
    read the same windows.
    """
    return keras.Sequential(
        [
            keras.Input(shape=(sequence_length,)),
            keras.layers.Reshape((sequence_length, 1)),
            keras.layers.Conv1D(CNN_FILTERS, CNN_KERNEL_SIZE, activation="relu"),
            keras.layers.Dropout(CNN_DROPOUT),
            keras.layers.Conv1D(CNN_FILTERS, CNN_KERNEL_SIZE, activation="relu"),
            keras.layers.GlobalMaxPooling1D(),
            keras.layers.Dense(CNN_DENSE_UNITS, activation="relu"),
            keras.layers.Dropout(CNN_DROPOUT),
            keras.layers.Dense(len(RainfallClass), activation="softmax"),
        ]
    )


def train_network(
    model: keras.Model, dataset: SequenceDataset, epochs: int, batch_size: int
) -> pd.DataFrame:
    """Fit on the training windows with balanced class weights, validating every epoch.

    Returns:
        One row per epoch (1-based ``epoch``) with every metric Keras reports.
    """
    model.compile(optimizer=OPTIMIZER, loss=LOSS, metrics=list(METRICS))
    progress = keras.callbacks.LambdaCallback(
        on_epoch_end=lambda epoch, logs: log.info(
            "Epoch %d/%d: %s",
            epoch + 1,
            epochs,
            ", ".join(f"{name} {value:.4f}" for name, value in logs.items()),
        )
    )
    history = model.fit(
        dataset.train.inputs,
        _one_hot(dataset.train),
        epochs=epochs,
        batch_size=batch_size,
        validation_data=(dataset.validation.inputs, _one_hot(dataset.validation)),
        class_weight=dataset.class_weights,
        callbacks=[progress],
        verbose=0,
    )
    table = pd.DataFrame(history.history)
    table.insert(0, "epoch", np.arange(1, len(table) + 1))
    return table


def predict_probabilities(model: keras.Model, windows: Windows) -> np.ndarray:
    """Class probabilities of each window, one column per class code."""
    return model.predict(windows.inputs, verbose=0)


def _one_hot(windows: Windows) -> np.ndarray:
    return keras.utils.to_categorical(windows.targets, num_classes=len(RainfallClass))
