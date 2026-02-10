#!/usr/bin/env node
/**
 * Run inference using a previously saved model.
 *
 * Usage:
 *   node scripts/predict.js --model file://./saved_models/my-model/model.json --input '[[1,2,3,4,5,6,7,8,9,10]]'
 */

const tf = require('@tensorflow/tfjs-node');
const { loadModel } = require('../src/models/persistence');
const { predict } = require('../src/training/predict');
const logging = require('../src/utils/logging');

const logger = logging.getLogger('predict-script');

function parseArgs() {
  const args = process.argv.slice(2);
  const parsed = {};

  for (let i = 0; i < args.length; i++) {
    if (args[i] === '--model' && args[i + 1]) {
      parsed.model = args[++i];
    } else if (args[i] === '--input' && args[i + 1]) {
      parsed.input = args[++i];
    } else if (args[i] === '--help' || args[i] === '-h') {
      console.log(
        'Usage: node scripts/predict.js --model <model-url> --input <json-array>\n\n' +
        'Options:\n' +
        '  --model <url>     URL to a saved model (e.g. file://./saved_models/my-model/model.json)\n' +
        '  --input <json>    JSON array of input data (e.g. \'[[1,2,3]]\')\n' +
        '  --help, -h        Show this help message\n'
      );
      process.exit(0);
    }
  }

  if (!parsed.model) {
    console.error('Error: --model <url> is required. Use --help for usage.');
    process.exit(1);
  }
  if (!parsed.input) {
    console.error('Error: --input <json> is required. Use --help for usage.');
    process.exit(1);
  }
  return parsed;
}

async function main() {
  const args = parseArgs();

  const model = await loadModel(args.model);

  let inputData;
  try {
    inputData = JSON.parse(args.input);
  } catch {
    console.error('Error: --input must be valid JSON (e.g. \'[[1,2,3]]\')');
    process.exit(1);
  }

  const predictions = predict(model, inputData);
  const values = await predictions.data();

  console.log('\nPredictions:');
  console.log(Array.from(values));

  predictions.dispose();
  logger.info('Inference complete.');
}

main().catch((err) => {
  console.error('Prediction failed:', err);
  process.exit(1);
});
