"""Evaluate the released Willett speech checkpoint on its labeled test TFRecords.

The checkpoint contains session-specific input projections and a shared stack of
unidirectional GRUs. Its CTC alphabet uses a final blank after the 40 speech
classes. No training records are needed to evaluate these frozen weights.
"""

from pathlib import Path

import numpy as np
import tensorflow as tf


def _test_batches(directory, dataset, batch_size):
    """Yield padded trials in the release's file and record order."""
    files = sorted(str(path) for path in directory.glob("*.tfrecord"))
    if not files:
        raise FileNotFoundError(f"No labeled TFRecords in {directory}")
    sequence = tf.io.FixedLenFeature([dataset.maxSeqElements], tf.int64)
    count = tf.io.FixedLenFeature([], tf.int64)
    fields = {
        "inputFeatures": tf.io.FixedLenSequenceFeature(
            [dataset.nInputFeatures], tf.float32, allow_missing=True
        ),
        "seqClassIDs": sequence,
        "transcription": sequence,
        "nSeqElements": count,
        "nTimeSteps": count,
    }
    examples = tf.data.TFRecordDataset(files)
    return examples.map(lambda raw: tf.io.parse_single_example(raw, fields)).padded_batch(
        batch_size
    )


def _dense(reader, prefix, activation=None):
    """Restore a fully connected layer from its saved kernel and bias."""
    kernel = reader.get_tensor(prefix + "/kernel/.ATTRIBUTES/VARIABLE_VALUE")
    bias = reader.get_tensor(prefix + "/bias/.ATTRIBUTES/VARIABLE_VALUE")
    layer = tf.keras.layers.Dense(
        bias.size, activation=activation, kernel_initializer="zeros"
    )
    layer.build((None, None, kernel.shape[0]))
    layer.set_weights([kernel, bias])
    return layer


class FrozenSpeechRecognizer:
    """Restore the evaluation network from the TensorFlow object checkpoint.

    Parameters
    ----------
    config : omegaconf.DictConfig
        The baseline's released args.yaml with local TFRecord directories.
    checkpoint : str
        A checkpoint prefix as returned by TensorFlow's latest_checkpoint.
    """

    def __init__(self, config, checkpoint):
        self.config = config
        model = config.model
        if (
            config.lossType != "ctc"
            or model.bidirectional
            or model.get("conv_kwargs")
            or model.subsampleFactor != 1
            or model.inputNetwork.nInputLayers != 1
        ):
            raise ValueError("Expected the unidirectional Willett baseline checkpoint")
        self.reader = tf.train.load_checkpoint(str(checkpoint))
        self.width = int(model.stack_kwargs.kernel_size)
        self.stride = int(model.stack_kwargs.strides)
        self.state = tf.constant(self._weight("net/initStates"))
        self.layers = []
        features = self.width * model.inputNetwork.inputLayerSizes[0]
        for index in range(model.nLayers):
            prefix = f"net/rnnLayers/{index}/cell/"
            layer = tf.keras.layers.GRU(
                model.nUnits,
                return_sequences=True,
                recurrent_initializer="zeros",
                kernel_initializer="zeros",
            )
            layer.build((None, None, features))
            layer.set_weights(
                [
                    self._weight(prefix + name)
                    for name in ("kernel", "recurrent_kernel", "bias")
                ]
            )
            self.layers.append(layer)
            features = model.nUnits
        self.readout = _dense(self.reader, "net/dense")
        self.smoothing = None
        if config.smoothInputs:
            sigma = config.smoothKernelSD
            radius = int(4 * sigma + 0.5)
            taps = np.exp(-0.5 * (np.arange(-radius, radius + 1) / sigma) ** 2)
            taps = (taps / taps.sum()).astype(np.float32)
            taps = taps[taps > 0.01]
            weights = tf.constant(taps / taps.sum())[None, :, None, None]
            self.smoothing = tf.tile(weights, [1, 1, config.dataset.nInputFeatures, 1])

    def _weight(self, name):
        return self.reader.get_tensor(name + "/.ATTRIBUTES/VARIABLE_VALUE")

    def session(self, index):
        """Return logits, CTC hypotheses, targets and error counts for one session."""
        dataset = self.config.dataset
        directory = Path(dataset.dataDir[index]) / dataset.sessions[index] / "test"
        day = dataset.datasetToLayerMap[index]
        mean = self._weight(f"normLayer_{day}/mean")
        variance = self._weight(f"normLayer_{day}/variance")
        scale = tf.maximum(tf.sqrt(variance), tf.keras.backend.epsilon())
        projection = _dense(
            self.reader,
            f"inputLayer_{day}/layer_with_weights-0",
            self.config.model.inputNetwork.activation,
        )
        batches = []
        for batch in _test_batches(directory, dataset, self.config.batchSize):
            # The published eval batches pad the raw signal before Gaussian filtering.
            x = (batch["inputFeatures"] - mean) / scale
            if self.smoothing is not None:
                x = tf.nn.depthwise_conv2d(
                    x[:, None], self.smoothing, [1, 1, 1, 1], "SAME"
                )[:, 0]
            if "channelMask" in self.config:
                x = x * tf.constant(self.config.channelMask, dtype=x.dtype)
            x = projection(x)
            windows = tf.image.extract_patches(
                x[:, None],
                sizes=[1, 1, self.width, 1],
                strides=[1, 1, self.stride, 1],
                rates=[1, 1, 1, 1],
                padding="VALID",
            )[:, 0]
            state = tf.repeat(self.state, tf.shape(windows)[0], axis=0)
            for layer in self.layers:
                windows = layer(windows, initial_state=state, training=False)
                state = None
            logits = self.readout(windows)
            lengths = tf.cast(
                (batch["nTimeSteps"] - self.width) // self.stride + 1, tf.int32
            )
            decoded, _ = tf.nn.ctc_greedy_decoder(
                tf.transpose(logits, [1, 0, 2]), lengths
            )
            target = tf.sparse.from_dense(batch["seqClassIDs"])
            truth = tf.SparseTensor(target.indices, target.values - 1, target.dense_shape)
            hypothesis = tf.sparse.to_dense(decoded[0], default_value=-1).numpy()
            padded = np.full(
                (hypothesis.shape[0], dataset.maxSeqElements), -1, dtype=np.int32
            )
            filled = min(hypothesis.shape[1], padded.shape[1])
            padded[:, :filled] = hypothesis[:, :filled]
            batches.append(
                {
                    "logits": logits.numpy(),
                    "logitLengths": lengths.numpy(),
                    "decodedSeqs": padded,
                    "editDistances": tf.edit_distance(
                        decoded[0], truth, normalize=False
                    ).numpy(),
                    "trueSeqLengths": batch["nSeqElements"].numpy(),
                    "trueSeqs": batch["seqClassIDs"].numpy() - 1,
                    "transcriptions": batch["transcription"].numpy(),
                }
            )
        if not batches:
            raise ValueError(f"No test trials in {directory}")
        longest = max(batch["logits"].shape[1] for batch in batches)
        for batch in batches:
            logits = batch["logits"]
            batch["logits"] = np.pad(
                logits, [(0, 0), (0, longest - logits.shape[1]), (0, 0)]
            )
        result = {
            key: np.concatenate([batch[key] for batch in batches]) for key in batches[0]
        }
        result["cer"] = result["editDistances"].sum() / float(
            result["trueSeqLengths"].sum()
        )
        result["seqErrorRate"] = np.empty(0, dtype=np.float64)
        return result
