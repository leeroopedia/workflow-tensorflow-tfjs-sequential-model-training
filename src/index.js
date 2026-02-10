/**
 * Public API for the Sequential Model Training workflow.
 *
 * Re-exports core modules so consumers can import from a single entry point:
 *   const { buildModel, compile, trainModel, evaluate, predict, saveModel } = require('./src');
 */

const { buildModel } = require('./models/model');
const { compile } = require('./training/compile');
const { trainModel } = require('./training/trainer');
const { evaluate } = require('./training/evaluate');
const { predict } = require('./training/predict');
const { saveModel, loadModel } = require('./models/persistence');
const { generateSyntheticData, normalizeFeatures } = require('./data/dataset');
const { loadConfig } = require('./utils/config');

module.exports = {
  buildModel,
  compile,
  trainModel,
  evaluate,
  predict,
  saveModel,
  loadModel,
  generateSyntheticData,
  normalizeFeatures,
  loadConfig,
};
