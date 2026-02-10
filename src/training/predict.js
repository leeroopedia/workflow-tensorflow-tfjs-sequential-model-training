/**
 * Inference — run predictions on new data.
 */

const tf = require('@tensorflow/tfjs-node');
const logging = require('../utils/logging');

const logger = logging.getLogger('predict');

/**
 * Run inference on new input data.
 *
 * @param {tf.Sequential} model - A trained Sequential model.
 * @param {tf.Tensor|number[][]} input - Input data as a Tensor or nested array.
 * @param {Object} [options]
 * @param {number} [options.batchSize=32] - Batch size for prediction.
 * @returns {tf.Tensor} Prediction tensor. Caller is responsible for disposal.
 */
function predict(model, input, options = {}) {
  const { batchSize = 32 } = options;

  const inputTensor = input instanceof tf.Tensor ? input : tf.tensor2d(input);

  logger.info(`Running inference on ${inputTensor.shape[0]} sample(s) ...`);

  const predictions = model.predict(inputTensor, { batchSize });

  // Dispose the temporary tensor if we created one.
  if (!(input instanceof tf.Tensor)) {
    inputTensor.dispose();
  }

  return predictions;
}

module.exports = { predict };
