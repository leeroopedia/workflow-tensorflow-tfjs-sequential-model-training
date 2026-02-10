/**
 * Model evaluation — compute loss and metrics on held-out data.
 */

const logging = require('../utils/logging');

const logger = logging.getLogger('evaluate');

/**
 * Evaluate a trained model on test data.
 *
 * @param {tf.Sequential} model - A trained Sequential model.
 * @param {tf.Tensor} xs - Test input tensor.
 * @param {tf.Tensor} ys - Test target tensor.
 * @param {Object} [options]
 * @param {number} [options.batchSize=32] - Batch size for evaluation.
 * @returns {{ loss: number, metrics: Object.<string, number> }} Evaluation results.
 */
function evaluate(model, xs, ys, options = {}) {
  const { batchSize = 32 } = options;

  logger.info('Evaluating model on test data ...');

  const result = model.evaluate(xs, ys, { batchSize });

  // model.evaluate returns a Scalar or Scalar[].
  const results = Array.isArray(result) ? result : [result];
  const metricNames = model.metricsNames;

  const output = {};
  metricNames.forEach((name, i) => {
    output[name] = results[i].dataSync()[0];
  });

  const lines = metricNames.map((n) => `  ${n}: ${output[n].toFixed(6)}`);
  logger.info(`Evaluation results:\n${lines.join('\n')}`);

  // Dispose scalar tensors.
  results.forEach((t) => t.dispose());

  return output;
}

module.exports = { evaluate };
