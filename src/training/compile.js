/**
 * Model compilation — configure optimizer, loss, and metrics.
 */

const logging = require('../utils/logging');

const logger = logging.getLogger('compile');

/**
 * Compile a model with the given optimizer, loss function, and metrics.
 *
 * @param {tf.Sequential} model - An uncompiled Sequential model.
 * @param {Object} config - Compilation configuration.
 * @param {string|Object} config.optimizer - Optimizer name ('adam', 'sgd', 'rmsprop') or tf.train.Optimizer instance.
 * @param {string|Function} config.loss - Loss function name ('meanSquaredError', 'categoricalCrossentropy', etc.).
 * @param {string[]} [config.metrics=[]] - Metrics to track during training.
 * @returns {void}
 */
function compile(model, config) {
  if (!config.optimizer) {
    throw new Error('config.optimizer is required');
  }
  if (!config.loss) {
    throw new Error('config.loss is required');
  }

  logger.info(
    `Compiling model — optimizer: ${config.optimizer}, loss: ${config.loss}, metrics: [${(config.metrics || []).join(', ')}]`
  );

  model.compile({
    optimizer: config.optimizer,
    loss: config.loss,
    metrics: config.metrics || [],
  });

  logger.info('Model compiled successfully');
}

module.exports = { compile };
