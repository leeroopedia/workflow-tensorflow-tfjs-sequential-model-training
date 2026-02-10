#!/usr/bin/env node
/**
 * End-to-end regression example.
 *
 * Trains a small neural network to approximate a linear function (y = 2x + 1)
 * using the Sequential Model Training workflow.
 *
 * Usage:
 *   node examples/regression.js
 */

const tf = require('@tensorflow/tfjs-node');
const { buildModel } = require('../src/models/model');
const { compile } = require('../src/training/compile');
const { trainModel } = require('../src/training/trainer');
const { evaluate } = require('../src/training/evaluate');
const { predict } = require('../src/training/predict');
const logging = require('../src/utils/logging');

const logger = logging.getLogger('example:regression');

async function main() {
  // ---------- Step 1: Define Model Architecture ----------
  const model = buildModel({
    inputShape: [1],
    layers: [
      { units: 16, activation: 'relu' },
      { units: 1 },
    ],
  });
  model.summary();

  // ---------- Step 2: Compile the Model ----------
  compile(model, {
    optimizer: 'adam',
    loss: 'meanSquaredError',
    metrics: ['mae'],
  });

  // ---------- Step 3: Prepare Training Data ----------
  // Learn y = 2x + 1 with some noise.
  const NUM_SAMPLES = 500;
  const xs = tf.randomUniform([NUM_SAMPLES, 1], -5, 5);
  const ys = xs.mul(2).add(1).add(tf.randomNormal([NUM_SAMPLES, 1]).mul(0.3));

  // ---------- Step 4: Train the Model ----------
  await trainModel(model, xs, ys, {
    epochs: 30,
    batchSize: 32,
    validationSplit: 0.2,
    earlyStopping: { enabled: true, monitor: 'val_loss', patience: 5 },
  });

  // ---------- Step 5: Evaluate the Model ----------
  const testXs = tf.tensor2d([[-3], [-1], [0], [1], [3]]);
  const testYs = testXs.mul(2).add(1);
  evaluate(model, testXs, testYs);

  // ---------- Step 6: Run Inference ----------
  const predictions = predict(model, [[-2], [0], [2], [4]]);
  const values = await predictions.data();
  console.log('\nPredictions for x = [-2, 0, 2, 4]:');
  console.log('  Expected (y = 2x + 1): [-3, 1, 5, 9]');
  console.log('  Predicted:', Array.from(values).map((v) => v.toFixed(2)));

  // ---------- Clean up ----------
  predictions.dispose();
  xs.dispose();
  ys.dispose();
  testXs.dispose();
  testYs.dispose();

  logger.info('Regression example complete.');
}

main().catch((err) => {
  console.error('Example failed:', err);
  process.exit(1);
});
