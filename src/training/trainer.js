/**
 * Training loop — wraps model.fit() with logging and early stopping.
 */

const tf = require('@tensorflow/tfjs-node');
const logging = require('../utils/logging');

const logger = logging.getLogger('trainer');

/**
 * Train a compiled model.
 *
 * @param {tf.Sequential} model - A compiled Sequential model.
 * @param {tf.Tensor} xs - Input feature tensor.
 * @param {tf.Tensor} ys - Target label tensor.
 * @param {Object} config - Training configuration.
 * @param {number} [config.epochs=50] - Number of epochs.
 * @param {number} [config.batchSize=32] - Samples per gradient update.
 * @param {number} [config.validationSplit=0] - Fraction of data for validation.
 * @param {boolean} [config.shuffle=true] - Shuffle training data each epoch.
 * @param {Object} [config.earlyStopping] - Early stopping configuration.
 * @param {boolean} [config.earlyStopping.enabled=false] - Enable early stopping.
 * @param {string} [config.earlyStopping.monitor='val_loss'] - Metric to monitor.
 * @param {number} [config.earlyStopping.patience=5] - Epochs without improvement before stopping.
 * @param {number} [config.earlyStopping.minDelta=0] - Minimum change to count as improvement.
 * @returns {Promise<tf.History>} Training history.
 */
async function trainModel(model, xs, ys, config = {}) {
  const {
    epochs = 50,
    batchSize = 32,
    validationSplit = 0,
    shuffle = true,
    earlyStopping = {},
  } = config;

  const callbacks = [];

  if (earlyStopping.enabled && validationSplit > 0) {
    callbacks.push(
      tf.callbacks.earlyStopping({
        monitor: earlyStopping.monitor || 'val_loss',
        patience: earlyStopping.patience || 5,
        minDelta: earlyStopping.minDelta || 0,
      })
    );
    logger.info(
      `Early stopping enabled — monitor: ${earlyStopping.monitor || 'val_loss'}, patience: ${earlyStopping.patience || 5}`
    );
  }

  logger.info(
    `Starting training — epochs: ${epochs}, batchSize: ${batchSize}, validationSplit: ${validationSplit}`
  );

  const history = await model.fit(xs, ys, {
    epochs,
    batchSize,
    validationSplit,
    shuffle,
    callbacks,
  });

  const finalLoss = history.history.loss[history.history.loss.length - 1];
  const trainedEpochs = history.history.loss.length;
  logger.info(
    `Training complete — ${trainedEpochs} epochs, final loss: ${finalLoss.toFixed(6)}`
  );

  return history;
}

module.exports = { trainModel };
