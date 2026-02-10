#!/usr/bin/env node
/**
 * Train a Sequential model using a JSON configuration file.
 *
 * Usage:
 *   node scripts/train.js --config config/default.json
 *   node scripts/train.js --config config/classification.json
 *   node scripts/train.js --help
 */

const path = require('path');
const { loadConfig } = require('../src/utils/config');
const { buildModel } = require('../src/models/model');
const { compile } = require('../src/training/compile');
const { trainModel } = require('../src/training/trainer');
const { evaluate } = require('../src/training/evaluate');
const { saveModel } = require('../src/models/persistence');
const {
  generateSyntheticData,
  generateClassificationData,
} = require('../src/data/dataset');
const logging = require('../src/utils/logging');

const logger = logging.getLogger('train');

function parseArgs() {
  const args = process.argv.slice(2);
  const parsed = {};

  for (let i = 0; i < args.length; i++) {
    if (args[i] === '--config' && args[i + 1]) {
      parsed.config = args[++i];
    } else if (args[i] === '--verbose') {
      parsed.verbose = true;
    } else if (args[i] === '--help' || args[i] === '-h') {
      console.log(
        'Usage: node scripts/train.js --config <path-to-config.json> [--verbose]\n\n' +
        'Options:\n' +
        '  --config <path>   Path to a JSON configuration file (required)\n' +
        '  --verbose         Enable debug-level logging\n' +
        '  --help, -h        Show this help message\n'
      );
      process.exit(0);
    }
  }

  if (!parsed.config) {
    console.error('Error: --config <path> is required. Use --help for usage.');
    process.exit(1);
  }
  return parsed;
}

async function main() {
  const args = parseArgs();

  if (args.verbose) {
    logging.setLevel('debug');
  }

  // 1. Load configuration.
  const config = loadConfig(args.config);
  logger.info(`Loaded config from ${args.config}`);

  // 2. Define model architecture.
  const model = buildModel(config.model);
  model.summary();

  // 3. Compile the model.
  compile(model, config.compile);

  // 4. Prepare training data.
  const isClassification = config.data.numClasses && config.data.numClasses > 1;
  const { xs, ys } = isClassification
    ? generateClassificationData({
        numSamples: config.data.numSamples,
        numFeatures: config.data.numFeatures,
        numClasses: config.data.numClasses,
      })
    : generateSyntheticData({
        numSamples: config.data.numSamples,
        numFeatures: config.data.numFeatures,
      });

  // 5. Train the model.
  const history = await trainModel(model, xs, ys, config.training);

  // 6. Evaluate the model (on training data for this demo).
  evaluate(model, xs, ys);

  // 7. Save the model.
  if (config.save && config.save.path) {
    await saveModel(model, config.save.path);
  }

  // Clean up tensors.
  xs.dispose();
  ys.dispose();

  logger.info('Pipeline complete.');
}

main().catch((err) => {
  console.error('Training failed:', err);
  process.exit(1);
});
