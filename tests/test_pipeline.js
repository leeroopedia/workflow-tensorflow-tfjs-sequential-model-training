#!/usr/bin/env node
/**
 * Basic integration test for the Sequential Model Training workflow.
 *
 * Verifies that each step of the pipeline executes without error and
 * produces expected outputs.
 *
 * Usage:
 *   node tests/test_pipeline.js
 */

const tf = require('@tensorflow/tfjs-node');
const { buildModel } = require('../src/models/model');
const { compile } = require('../src/training/compile');
const { trainModel } = require('../src/training/trainer');
const { evaluate } = require('../src/training/evaluate');
const { predict } = require('../src/training/predict');
const { generateSyntheticData } = require('../src/data/dataset');

let passed = 0;
let failed = 0;

function assert(condition, message) {
  if (condition) {
    passed++;
    console.log(`  PASS: ${message}`);
  } else {
    failed++;
    console.error(`  FAIL: ${message}`);
  }
}

async function testBuildModel() {
  console.log('\n[Test] buildModel');

  const model = buildModel({
    inputShape: [4],
    layers: [
      { units: 8, activation: 'relu' },
      { units: 1 },
    ],
  });

  assert(model instanceof tf.Sequential, 'returns a Sequential model');
  assert(model.layers.length === 2, 'has 2 layers');
  assert(model.layers[0].units === 8, 'first layer has 8 units');
}

async function testCompile() {
  console.log('\n[Test] compile');

  const model = buildModel({
    inputShape: [4],
    layers: [{ units: 1 }],
  });

  compile(model, {
    optimizer: 'adam',
    loss: 'meanSquaredError',
    metrics: ['mae'],
  });

  assert(model.optimizer != null, 'optimizer is set after compile');
}

async function testTrainModel() {
  console.log('\n[Test] trainModel');

  const model = buildModel({
    inputShape: [2],
    layers: [
      { units: 4, activation: 'relu' },
      { units: 1 },
    ],
  });

  compile(model, {
    optimizer: 'adam',
    loss: 'meanSquaredError',
  });

  const { xs, ys } = generateSyntheticData({
    numSamples: 50,
    numFeatures: 2,
  });

  const history = await trainModel(model, xs, ys, {
    epochs: 3,
    batchSize: 16,
  });

  assert(history.history.loss.length === 3, 'trained for 3 epochs');
  assert(typeof history.history.loss[0] === 'number', 'loss is a number');

  xs.dispose();
  ys.dispose();
}

async function testEvaluate() {
  console.log('\n[Test] evaluate');

  const model = buildModel({
    inputShape: [2],
    layers: [{ units: 1 }],
  });

  compile(model, {
    optimizer: 'sgd',
    loss: 'meanSquaredError',
    metrics: ['mae'],
  });

  const xs = tf.randomNormal([20, 2]);
  const ys = tf.randomNormal([20, 1]);

  const results = evaluate(model, xs, ys);

  assert(typeof results.loss === 'number', 'loss is a number');
  assert(typeof results.mae === 'number', 'mae metric is a number');

  xs.dispose();
  ys.dispose();
}

async function testPredict() {
  console.log('\n[Test] predict');

  const model = buildModel({
    inputShape: [3],
    layers: [{ units: 2 }],
  });

  compile(model, {
    optimizer: 'adam',
    loss: 'meanSquaredError',
  });

  const preds = predict(model, [[1, 2, 3], [4, 5, 6]]);

  assert(preds.shape[0] === 2, 'batch size is 2');
  assert(preds.shape[1] === 2, 'output dimension is 2');

  preds.dispose();
}

async function main() {
  console.log('=== Sequential Model Training Pipeline Tests ===');

  await testBuildModel();
  await testCompile();
  await testTrainModel();
  await testEvaluate();
  await testPredict();

  console.log(`\n=== Results: ${passed} passed, ${failed} failed ===`);
  process.exit(failed > 0 ? 1 : 0);
}

main().catch((err) => {
  console.error('Test suite crashed:', err);
  process.exit(1);
});
