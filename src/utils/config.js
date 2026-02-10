/**
 * Configuration loader — reads JSON config files from the config/ directory.
 */

const fs = require('fs');
const path = require('path');

/**
 * Load and parse a JSON configuration file.
 *
 * @param {string} configPath - Absolute or relative path to a JSON config file.
 * @returns {Object} Parsed configuration object.
 */
function loadConfig(configPath) {
  const resolved = path.resolve(configPath);
  if (!fs.existsSync(resolved)) {
    throw new Error(`Config file not found: ${resolved}`);
  }
  const raw = fs.readFileSync(resolved, 'utf-8');
  return JSON.parse(raw);
}

module.exports = { loadConfig };
