# TensorFlow.js Sequential Model Training

> Build, compile, train, evaluate, and run inference on a Sequential neural network entirely in JavaScript using TensorFlow.js.

## Overview

### What is this?

A complete, ready-to-run workflow for training neural networks in Node.js using the TensorFlow.js Layers API. It walks through every step of the model lifecycle — from defining an architecture and preparing data, through training and evaluation, to saving a trained model for later use.

### Why use this?

Training ML models usually means setting up a Python environment with TensorFlow or PyTorch. This workflow lets you stay entirely within the JavaScript/Node.js ecosystem. That matters when your application is already JS-based, when you want to prototype quickly without switching languages, or when you need to run training close to a JS runtime (e.g. on-device in a browser or in a serverless Node function).

### When to use this?

Use this workflow when you:

- Need to train a neural network from scratch in a JavaScript environment
- Want a structured starting point for TensorFlow.js experiments
- Are building a Node.js application that includes an ML training step

**Example use cases:**

- Regression: predicting a continuous value from numerical features
- Classification: assigning inputs to one of several categories
- Quick prototyping: verifying a model architecture before scaling up
- Education: learning the TensorFlow.js training API step-by-step

---

## Quick Start

### Prerequisites

- Node.js 18+ (LTS recommended)
- npm

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-tensorflow-tfjs-sequential-model-training.git
cd workflow-tensorflow-tfjs-sequential-model-training
npm install
```

### Basic Usage

```bash
# Train a regression model with default settings
npm run train -- --config config/default.json

# Train a classification model
npm run train -- --config config/classification.json

# Run the regression example (self-contained)
npm run example:regression

# Run the classification example (self-contained)
npm run example:classification
```

---

## Project Structure

```
workflow-tensorflow-tfjs-sequential-model-training/
├── README.md
├── package.json
├── .gitignore
├── config/
│   ├── default.json              # Regression config (10-feature synthetic data)
│   └── classification.json       # Multi-class classification config
├── src/
│   ├── index.js                  # Public API entry point
│   ├── data/
│   │   └── dataset.js            # Data generation and normalization
│   ├── models/
│   │   ├── model.js              # Sequential model builder
│   │   └── persistence.js        # Save / load models
│   ├── training/
│   │   ├── compile.js            # Model compilation (optimizer, loss, metrics)
│   │   ├── trainer.js            # Training loop with early stopping
│   │   ├── evaluate.js           # Evaluation on held-out data
│   │   └── predict.js            # Inference on new data
│   └── utils/
│       ├── config.js             # JSON config loader
│       └── logging.js            # Timestamped logging utility
├── scripts/
│   ├── train.js                  # CLI: full train pipeline
│   ├── evaluate.js               # CLI: evaluate a saved model
│   └── predict.js                # CLI: run inference with a saved model
├── examples/
│   ├── regression.js             # Self-contained regression demo (y = 2x + 1)
│   └── classification.js         # Self-contained 3-class classification demo
└── tests/
    └── test_pipeline.js          # Integration tests for each workflow step
```

**Why this structure?**

The code is organized by responsibility: `data/` handles data preparation, `models/` owns architecture and persistence, `training/` covers compile/train/evaluate/predict, and `utils/` provides shared helpers. This mirrors ML training project conventions and keeps each file focused on a single concern. The `scripts/` directory provides CLI entry points, while `examples/` offers self-contained demos that don't require configuration files.

---

## Configuration

All training parameters are stored in JSON files under `config/`. Pass one to the training script with `--config`.

### Key Parameters

| Parameter | Location | Description | Default |
|-----------|----------|-------------|---------|
| `model.inputShape` | `model` | Input dimensions (excluding batch) | `[10]` |
| `model.layers[].units` | `model` | Output units per dense layer | — |
| `model.layers[].activation` | `model` | Activation function (`relu`, `sigmoid`, `softmax`, etc.) | `linear` |
| `compile.optimizer` | `compile` | Optimizer name (`adam`, `sgd`, `rmsprop`) | `adam` |
| `compile.loss` | `compile` | Loss function (`meanSquaredError`, `categoricalCrossentropy`, etc.) | — |
| `compile.metrics` | `compile` | Metrics to track during training | `[]` |
| `training.epochs` | `training` | Number of training epochs | `50` |
| `training.batchSize` | `training` | Samples per gradient update | `32` |
| `training.validationSplit` | `training` | Fraction of data for validation | `0.2` |
| `training.earlyStopping.enabled` | `training` | Stop training when metric stops improving | `true` |
| `training.earlyStopping.patience` | `training` | Epochs to wait before stopping | `5` |

---

## Detailed Usage

### Step-by-Step Workflow

The workflow follows seven sequential steps, matching the TensorFlow.js Layers API lifecycle:

**1. Define Model Architecture** — Create a `tf.sequential()` model and add dense layers:

```javascript
const { buildModel } = require('./src');
const model = buildModel({
  inputShape: [10],
  layers: [
    { units: 64, activation: 'relu' },
    { units: 32, activation: 'relu' },
    { units: 1 },
  ],
});
```

**2. Compile the Model** — Set optimizer, loss, and metrics:

```javascript
const { compile } = require('./src');
compile(model, {
  optimizer: 'adam',
  loss: 'meanSquaredError',
  metrics: ['mae'],
});
```

**3. Prepare Training Data** — Create or load feature/label tensors:

```javascript
const { generateSyntheticData } = require('./src');
const { xs, ys } = generateSyntheticData({ numSamples: 1000, numFeatures: 10 });
```

**4. Train the Model** — Run the training loop:

```javascript
const { trainModel } = require('./src');
const history = await trainModel(model, xs, ys, {
  epochs: 50,
  batchSize: 32,
  validationSplit: 0.2,
  earlyStopping: { enabled: true, monitor: 'val_loss', patience: 5 },
});
```

**5. Evaluate the Model** — Compute loss and metrics on test data:

```javascript
const { evaluate } = require('./src');
const results = evaluate(model, testXs, testYs);
// results = { loss: 0.0123, mae: 0.0891 }
```

**6. Run Inference** — Predict on new inputs:

```javascript
const { predict } = require('./src');
const predictions = predict(model, [[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]]);
const values = await predictions.data();
predictions.dispose();
```

**7. Save the Model** — Persist for later use:

```javascript
const { saveModel } = require('./src');
await saveModel(model, 'file://./saved_models/my-model');
```

### CLI Scripts

```bash
# Full training pipeline from a config file
node scripts/train.js --config config/default.json --verbose

# Evaluate a saved model (generates synthetic test data)
node scripts/evaluate.js --model file://./saved_models/my-model/model.json

# Run inference on specific inputs
node scripts/predict.js \
  --model file://./saved_models/my-model/model.json \
  --input '[[1,2,3,4,5,6,7,8,9,10]]'
```

### Using Your Own Data

Replace the synthetic data generation with your own data loading:

```javascript
const tf = require('@tensorflow/tfjs-node');
const fs = require('fs');

// Example: load from a JSON file
const raw = JSON.parse(fs.readFileSync('my_data.json', 'utf-8'));
const xs = tf.tensor2d(raw.features);
const ys = tf.tensor2d(raw.labels);
```

---

## Development

### Running Tests

```bash
npm test
```

### Verifying Syntax

```bash
node -c src/**/*.js scripts/*.js examples/*.js tests/*.js
```

---

## References

- [TensorFlow.js API Reference](https://js.tensorflow.org/api/latest/)
- [TensorFlow.js Tutorials](https://js.tensorflow.org/tutorials/)
- [TensorFlow.js GitHub Repository](https://github.com/tensorflow/tfjs)
- [Keras Sequential Model Guide](https://www.tensorflow.org/guide/keras/sequential_model) (Python equivalent)

---

## License

Apache-2.0
