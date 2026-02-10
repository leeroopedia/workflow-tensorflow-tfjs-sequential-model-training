#!/usr/bin/env node
/**
 * Evaluate a previously saved model on test data.
 *
 * Usage:
 *   node scripts/evaluate.js --model file://./saved_models/my-model/model.json
 */

const tf = require('@tensorflow/tfjs-node');
const { loadModel } = require('../src/models/persistence');
const { evaluate } = require('../src/training/evaluate');
const { generateSyntheticData } = require('../src/data/dataset');
const logging = require('../src/utils/logging');

const logger = logging.getLogger('evaluate-script');

function parseArgs() {
  const args = process.argv.slice(2);
  const parsed = {};

  for (let i = 0; i < args.length; i++) {
    if (args[i] === '--model' && args[i + 1]) {
      parsed.model = args[++i];
    } else if (args[i] === '--help' || args[i] === '-h') {
      console.log(
        'Usage: node scripts/evaluate.js --model <model-url>\n\n' +
        'Options:\n' +
        '  --model <url>   URL to a saved model (e.g. file://./saved_models/my-model/model.json)\n' +
        '  --help, -h      Show this help message\n'
      );
      process.exit(0);
    }
  }

  if (!parsed.model) {
    console.error('Error: --model <url> is required. Use --help for usage.');
    process.exit(1);
  }
  return parsed;
}

async function main() {
  const args = parseArgs();

  const model = await loadModel(args.model);
  model.summary();

  // Generate synthetic test data matching the model's input shape.
  const inputShape = model.inputs[0].shape.slice(1); // remove batch dim
  const numFeatures = inputShape.reduce((a, b) => a * b, 1);

  logger.info(`Generating test data with ${numFeatures} features ...`);
  const { xs, ys } = generateSyntheticData({
    numSamples: 200,
    numFeatures,
  });

  const results = evaluate(model, xs, ys);

  xs.dispose();
  ys.dispose();
  logger.info('Evaluation complete.');
}

main().catch((err) => {
  console.error('Evaluation failed:', err);
  process.exit(1);
});
