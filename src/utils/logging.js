/**
 * Lightweight logging utility.
 *
 * Provides timestamped, levelled log output in a format similar to Python's
 * logging module.
 */

const LEVELS = { debug: 0, info: 1, warn: 2, error: 3 };

let globalLevel = LEVELS.info;

/**
 * Set the global minimum log level.
 *
 * @param {'debug'|'info'|'warn'|'error'} level
 */
function setLevel(level) {
  globalLevel = LEVELS[level] ?? LEVELS.info;
}

/**
 * Create a named logger.
 *
 * @param {string} name - Logger name shown in output.
 * @returns {{ debug: Function, info: Function, warn: Function, error: Function }}
 */
function getLogger(name) {
  function emit(level, msg) {
    if (LEVELS[level] < globalLevel) return;
    const ts = new Date().toISOString();
    const tag = level.toUpperCase().padEnd(5);
    console.log(`${ts} | ${tag} | ${name} | ${msg}`);
  }

  return {
    debug: (msg) => emit('debug', msg),
    info: (msg) => emit('info', msg),
    warn: (msg) => emit('warn', msg),
    error: (msg) => emit('error', msg),
  };
}

module.exports = { getLogger, setLevel };
