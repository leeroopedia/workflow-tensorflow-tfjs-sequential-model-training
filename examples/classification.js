#!/usr/bin/env node
/**
 * End-to-end multi-class classification example.
 *
 * Generates a synthetic 3-class dataset and trains a classifier using
 * the Sequential Model Training workflow.
 *
 * Usage:
 *   node examples/classification.js
 */

const tf = require('@tensorflow/tfjs-node');
const { buildModel } = require('../src/models/model');
const { compile } = require('../src/training/compile');
const { trainModel } = require('../src/training/trainer');
const { evaluate } = require('../src/training/evaluate');
const { predict } = require('../src/training/predict');
const { generateClassificationData } = require('../src/data/dataset');
const logging = require('../src/utils/logging');

const logger = logging.getLogger('example:classification');

async function main() {
  // ---------- Step 1: Define Model Architecture ----------
  const model = buildModel({
    inputShape: [4],
    layers: [
      { units: 64, activation: 'relu' },
      { units: 32, activation: 'relu' },
      { units: 3, activation: 'softmax' },
    ],
  });
  model.summary();

  // ---------- Step 2: Compile the Model ----------
  compile(model, {
    optimizer: 'adam',
    loss: 'categoricalCrossentropy',
    metrics: ['accuracy'],
  });

  // ---------- Step 3: Prepare Training Data ----------
  const { xs, ys } = generateClassificationData({
    numSamples: 300,
    numFeatures: 4,
    numClasses: 3,
    noise: 0.3,
  });

  // ---------- Step 4: Train the Model ----------
  await trainModel(model, xs, ys, {
    epochs: 60,
    batchSize: 16,
    validationSplit: 0.2,
    earlyStopping: { enabled: true, monitor: 'val_loss', patience: 10 },
  });

  // ---------- Step 5: Evaluate the Model ----------
  evaluate(model, xs, ys);

  // ---------- Step 6: Run Inference ----------
  // Predict on a few synthetic samples.
  const sampleInput = xs.slice([0], [5]);
  const predictions = predict(model, sampleInput);
  const predArray = await predictions.array();

  console.log('\nSample predictions (class probabilities):');
  predArray.forEach((probs, i) => {
    const classIdx = probs.indexOf(Math.max(...probs));
    console.log(
      `  Sample ${i}: class ${classIdx}  [${probs.map((p) => p.toFixed(3)).join(', ')}]`
    );
  });

  // ---------- Clean up ----------
  predictions.dispose();
  sampleInput.dispose();
  xs.dispose();
  ys.dispose();

  logger.info('Classification example complete.');
}

main().catch((err) => {
  console.error('Example failed:', err);
  process.exit(1);
});
