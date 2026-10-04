"""The LSTM, the CNN and the multivariate LSTM next-hour classifiers: seeding, architectures,
training and prediction.

The LSTM and CNN architectures are the published ones (LSTM: 3Sigma-STR, IEEE RTSI 2025; CNN:
the multivariate project). The multivariate LSTM is this repository's extension, not in the
paper: the published LSTM reading the weather covariates beside each hour's code. The sizes
were never parameters of the notebooks, so they are constants here; the configuration holds
what the notebooks took as arguments.
"""

import logging

import keras
import numpy as np
import pandas as pd
import tensorflow as tf

from helpers.analysis.sequence_dataset import SequenceDataset, Split, Windows
from helpers.analysis.weather_covariates import COVARIATE_CHANNELS, MultivariateDataset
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
# Names of the multivariate LSTM's inputs; Keras matches the arrays it is given to them by name.
CLASS_CODES_INPUT = "class_codes"
COVARIATES_INPUT = "covariates"
# What Keras fits and predicts from: one array for one input, or one array per input name.
NetworkInputs = np.ndarray | dict[str, np.ndarray]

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


def build_multivariate_lstm(sequence_length: int) -> keras.Model:
    """The published LSTM reading each hour's covariate channels beside its embedded code.

    The covariates join the embedding at the input, so every later layer is the published
    one: with zero weights on the covariates the model is the published LSTM.
    """
    codes = keras.Input(shape=(sequence_length,), name=CLASS_CODES_INPUT)
    covariates = keras.Input(shape=(sequence_length, COVARIATE_CHANNELS), name=COVARIATES_INPUT)
    embedded = keras.layers.Embedding(input_dim=len(RainfallClass), output_dim=EMBEDDING_DIM)(codes)
    hidden = keras.layers.Concatenate()([embedded, covariates])
    hidden = keras.layers.LSTM(LSTM_UNITS, return_sequences=True)(hidden)
    hidden = keras.layers.Dropout(LSTM_DROPOUT)(hidden)
    hidden = keras.layers.LSTM(LSTM_UNITS)(hidden)
    hidden = keras.layers.Dropout(LSTM_DROPOUT)(hidden)
    probabilities = keras.layers.Dense(len(RainfallClass), activation="softmax")(hidden)
    return keras.Model(
        inputs={CLASS_CODES_INPUT: codes, COVARIATES_INPUT: covariates}, outputs=probabilities
    )


def train_network(
    model: keras.Model, dataset: SequenceDataset, epochs: int, batch_size: int
) -> pd.DataFrame:
    """Fit on the training windows with balanced class weights, validating every epoch.

    Returns:
        One row per epoch (1-based ``epoch``) with every metric Keras reports.
    """
    return _fit(model, dataset.train.inputs, dataset.validation.inputs, dataset, epochs, batch_size)


def train_multivariate_network(
    model: keras.Model, dataset: MultivariateDataset, epochs: int, batch_size: int
) -> pd.DataFrame:
    """Fit as `train_network` does, on the training windows' codes and covariates.

    Returns:
        One row per epoch (1-based ``epoch``) with every metric Keras reports.
    """
    return _fit(
        model,
        _multivariate_inputs(dataset, Split.TRAIN),
        _multivariate_inputs(dataset, Split.VALIDATION),
        dataset.classes,
        epochs,
        batch_size,
    )


def predict_probabilities(model: keras.Model, windows: Windows) -> np.ndarray:
    """Class probabilities of each window, one column per class code."""
    return model.predict(windows.inputs, verbose=0)


def predict_multivariate_probabilities(
    model: keras.Model, dataset: MultivariateDataset, split: Split
) -> np.ndarray:
    """Class probabilities of each window of a split, one column per class code."""
    return model.predict(_multivariate_inputs(dataset, split), verbose=0)


def _fit(
    model: keras.Model,
    train_inputs: NetworkInputs,
    validation_inputs: NetworkInputs,
    dataset: SequenceDataset,
    epochs: int,
    batch_size: int,
) -> pd.DataFrame:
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
        train_inputs,
        _one_hot(dataset.train),
        epochs=epochs,
        batch_size=batch_size,
        validation_data=(validation_inputs, _one_hot(dataset.validation)),
        class_weight=dataset.class_weights,
        callbacks=[progress],
        verbose=0,
    )
    table = pd.DataFrame(history.history)
    table.insert(0, "epoch", np.arange(1, len(table) + 1))
    return table


def _multivariate_inputs(dataset: MultivariateDataset, split: Split) -> dict[str, np.ndarray]:
    # The Keras boundary, beside the model that names the inputs.
    return {
        CLASS_CODES_INPUT: dataset.classes.splits[split].inputs,
        COVARIATES_INPUT: dataset.windows(split),
    }


def _one_hot(windows: Windows) -> np.ndarray:
    return keras.utils.to_categorical(windows.targets, num_classes=len(RainfallClass))
