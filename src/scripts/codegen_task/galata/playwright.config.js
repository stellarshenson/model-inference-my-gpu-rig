/**
 * Galata configuration for the E30 benchmark screenshot: one test against a JupyterLab that has the trial's
 * extension installed. The port comes from JUPYTER_TEST_PORT on both ends, and a server already listening on it
 * is never adopted.
 */
const baseConfig = require('@jupyterlab/galata/lib/playwright-config');

const PORT = process.env.JUPYTER_TEST_PORT || '8890';
const BASE_URL = `http://localhost:${PORT}`;

module.exports = {
  ...baseConfig,
  testDir: './tests',
  outputDir: process.env.BENCH_TEST_RESULTS || 'test-results',
  reporter: 'line',
  workers: 1,
  retries: 0,
  use: { ...baseConfig.use, baseURL: BASE_URL, video: 'off', trace: 'off' },
  webServer: {
    command: 'jupyter lab --config jupyter_server_test_config.py',
    url: `${BASE_URL}/lab`,
    timeout: 120 * 1000,
    reuseExistingServer: false
  }
};
