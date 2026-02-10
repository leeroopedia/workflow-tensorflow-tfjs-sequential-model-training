/**
 * Data preparation utilities.
 *
 * Helpers for creating tensors from raw arrays and generating synthetic
 * datasets for quick experimentation.
 */

const tf = require('@tensorflow/tfjs-node');
const logging = require('../utils/logging');

const logger = logging.getLogger('dataset');

/**
 * Generate a synthetic regression dataset where y ≈ X·w + noise.
 *
 * Useful for verifying that the training pipeline works end-to-end
 * before plugging in real data.
 *
 * @param {Object} options
 * @param {number} options.numSamples - Number of data points to generate.
 * @param {number} options.numFeatures - Dimensionality of each input sample.
 * @param {number} [options.noise=0.1] - Std-dev of Gaussian noise added to targets.
 * @returns {{ xs: tf.Tensor2D, ys: tf.Tensor2D }} Feature and target tensors.
 */
function generateSyntheticData({ numSamples, numFeatures, noise = 0.1 }) {
  logger.info(
    `Generating synthetic data: ${numSamples} samples, ${numFeatures} features`
  );

  return tf.tidy(() => {
    // Random features from a standard normal distribution.
    const xs = tf.randomNormal([numSamples, numFeatures]);

    // Hidden true weights.
    const trueWeights = tf.randomNormal([numFeatures, 1]);

    // y = X·w + noise
    const signal = tf.matMul(xs, trueWeights);
    const noiseTensor = tf.randomNormal([numSamples, 1]).mul(noise);
    const ys = signal.add(noiseTensor);

    // Keep tensors outside tf.tidy so they are not disposed.
    return { xs: xs.clone(), ys: ys.clone() };
  });
}

/**
 * Generate a synthetic multi-class classification dataset.
 *
 * Creates clusters of points around random centroids, one cluster per class.
 *
 * @param {Object} options
 * @param {number} options.numSamples - Total number of data points.
 * @param {number} options.numFeatures - Dimensionality of each input sample.
 * @param {number} options.numClasses - Number of classes.
 * @param {number} [options.noise=0.3] - Spread of each cluster.
 * @returns {{ xs: tf.Tensor2D, ys: tf.Tensor2D }} Features and one-hot encoded labels.
 */
function generateClassificationData({
  numSamples,
  numFeatures,
  numClasses,
  noise = 0.3,
}) {
  logger.info(
    `Generating classification data: ${numSamples} samples, ${numFeatures} features, ${numClasses} classes`
  );

  const samplesPerClass = Math.floor(numSamples / numClasses);
  const xArrays = [];
  const yArrays = [];

  for (let c = 0; c < numClasses; c++) {
    // Random centroid for this class.
    const centroid = Array.from({ length: numFeatures }, () =>
      (Math.random() - 0.5) * 4
    );

    for (let i = 0; i < samplesPerClass; i++) {
      const point = centroid.map(
        (v) => v + (Math.random() - 0.5) * 2 * noise
      );
      xArrays.push(point);

      const oneHot = new Array(numClasses).fill(0);
      oneHot[c] = 1;
      yArrays.push(oneHot);
    }
  }

  const xs = tf.tensor2d(xArrays);
  const ys = tf.tensor2d(yArrays);
  return { xs, ys };
}

/**
 * Min-max normalise feature columns to the [0, 1] range.
 *
 * @param {tf.Tensor2D} xs - Feature tensor of shape [samples, features].
 * @returns {{ normalized: tf.Tensor2D, min: tf.Tensor, max: tf.Tensor }}
 */
function normalizeFeatures(xs) {
  const min = xs.min(0);
  const max = xs.max(0);
  const range = max.sub(min).add(1e-7); // avoid division by zero
  const normalized = xs.sub(min).div(range);
  return { normalized, min, max };
}

module.exports = {
  generateSyntheticData,
  generateClassificationData,
  normalizeFeatures,
};
