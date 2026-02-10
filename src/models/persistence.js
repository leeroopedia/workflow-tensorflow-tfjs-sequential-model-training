/**
 * Model persistence — save and load trained models.
 *
 * Supports the standard TensorFlow.js save destinations:
 *   - file://   (Node.js file system)
 *   - http(s):// (upload to a server)
 *   - localstorage:// / indexeddb:// (browser)
 */

const tf = require('@tensorflow/tfjs-node');
const logging = require('../utils/logging');

const logger = logging.getLogger('persistence');

/**
 * Save a model to the given destination.
 *
 * @param {tf.LayersModel} model - The model to save.
 * @param {string} handlerOrURL - Destination URL (e.g. 'file://./saved_models/my-model').
 * @param {Object} [options] - Save options.
 * @param {boolean} [options.includeOptimizer=false] - Whether to save optimizer state.
 * @returns {Promise<Object>} Save result metadata.
 */
async function saveModel(model, handlerOrURL, options = {}) {
  logger.info(`Saving model to ${handlerOrURL} ...`);
  const result = await model.save(handlerOrURL, options);
  logger.info(
    `Model saved. Topology: ${result.modelArtifactsInfo.modelTopologyBytes} bytes, ` +
    `Weights: ${result.modelArtifactsInfo.weightDataBytes} bytes`
  );
  return result;
}

/**
 * Load a previously saved model.
 *
 * @param {string} handlerOrURL - Source URL to load from.
 * @returns {Promise<tf.LayersModel>} The loaded model.
 */
async function loadModel(handlerOrURL) {
  logger.info(`Loading model from ${handlerOrURL} ...`);
  const model = await tf.loadLayersModel(handlerOrURL);
  logger.info(`Model loaded: ${model.name}`);
  return model;
}

module.exports = { saveModel, loadModel };
