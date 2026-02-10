/**
 * Model architecture definition.
 *
 * Provides helpers for building a tf.sequential model from a JSON config
 * or from explicit layer specifications.
 */

const tf = require('@tensorflow/tfjs-node');

/**
 * Build a Sequential model from a configuration object.
 *
 * @param {Object} config - Model configuration.
 * @param {number[]} config.inputShape - Shape of the input (excluding batch dimension).
 * @param {Object[]} config.layers - Array of layer definitions.
 * @param {number}  config.layers[].units - Number of output units.
 * @param {string}  [config.layers[].activation='linear'] - Activation function name.
 * @param {number}  [config.layers[].dropoutRate] - If provided, a dropout layer is inserted after this dense layer.
 * @returns {tf.Sequential} An uncompiled Sequential model.
 *
 * @example
 *   const model = buildModel({
 *     inputShape: [10],
 *     layers: [
 *       { units: 64, activation: 'relu' },
 *       { units: 32, activation: 'relu', dropoutRate: 0.2 },
 *       { units: 1 }
 *     ]
 *   });
 */
function buildModel(config) {
  if (!config || !config.inputShape) {
    throw new Error('config.inputShape is required');
  }
  if (!config.layers || config.layers.length === 0) {
    throw new Error('config.layers must contain at least one layer definition');
  }

  const model = tf.sequential();

  config.layers.forEach((layerDef, idx) => {
    const denseArgs = {
      units: layerDef.units,
      activation: layerDef.activation || 'linear',
    };

    // First layer needs inputShape.
    if (idx === 0) {
      denseArgs.inputShape = config.inputShape;
    }

    model.add(tf.layers.dense(denseArgs));

    // Optional dropout after this layer.
    if (layerDef.dropoutRate && layerDef.dropoutRate > 0) {
      model.add(tf.layers.dropout({ rate: layerDef.dropoutRate }));
    }
  });

  return model;
}

module.exports = { buildModel };
