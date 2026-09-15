---
name: jupyterlab-extension
description: JupyterLab extension development - testing strategy, CI/CD workflows, jupyter-releaser, common caveats, TypeScript compatibility, syntax highlighting, and local development patterns. Triggered on explicit user request, when working on a JupyterLab extension project, or when entering planning mode for JupyterLab extension work.
---

# JupyterLab Extension Development Notes

Guidelines and tips for developing JupyterLab extensions with jupyter-releaser CI/CD.

For any UI or styling work, follow the lab's design system. The canonical visual
reference is the **Extension Design System** -
[design-system/extension-design-system.dc.html](design-system/extension-design-system.dc.html)
(open in a browser; it renders via the bundled `support.js`). It is the source of
truth for controls (buttons, inputs, badges, banners, progress, tabs, tooltips),
layouts (side panel, dialogs, activity bar, sections, cards, lists, tables) and the
overall look (colour tokens, typography, spacing) - including the
`@jupyterlab/ui-components` build patterns in its per-section Build notes.
[design-language.md](design-language.md) layers the repo-specific directives on top -
canonical reference implementations to copy from, the class-naming convention, and
family-specific interaction patterns - without restating what the HTML shows.

[references/](references/README.md) holds a catalogue of worked recipes for problems that
have already cost real debugging time - start there when the task matches one. Currently:
[galata-testing.md](references/galata-testing.md) for Playwright/Galata integration tests
(port collisions, toasts, spawning a real CLI from a test, WebAuthn, and the ways a suite
passes while testing nothing).

## Testing Strategy

When implementing tests for a JupyterLab extension, Claude should investigate the extension architecture and ask targeted questions about test implementation.

### Investigation Questions

Before suggesting tests, Claude MUST examine:

1. **Server Extension Check**: Does the extension have Python server-side code?
   - Look for handlers in `routes.py` or similar
   - Check for background tasks, periodic callbacks, or state management
   - Review `__init__.py` for `_load_jupyter_server_extension` function

2. **Frontend Extension Check**: Does the extension have TypeScript frontend code?
   - Look for `src/index.ts` or similar entry point
   - Check for widget creation, commands, or settings registration
   - Review `package.json` for `@jupyterlab/*` dependencies

3. **UI Interaction Check**: Does the extension render visible UI components?
   - Sidebars, panels, dialogs, or widgets
   - Toolbar buttons or menu items
   - User-facing notifications or status indicators

### Test Implementation Questions

Based on investigation, ask the user about test implementation priorities:

**For Server Extensions (Python)**:
> "This extension has server-side Python code with [handlers/culler/endpoints]. Should I implement pytest tests for:
> 1. Unit tests for core logic (e.g., idle timeout calculations, resource detection)
> 2. Handler tests with mocked tornado requests
> 3. Integration tests with a running Jupyter server (requires pytest-jupyter)
>
> Recommend starting with option 1 for fastest feedback loop."

**For Frontend Extensions (TypeScript)**:
> "This extension has frontend TypeScript code. Should I implement Jest tests for:
> 1. Unit tests for utility functions and data transformations
> 2. Mock-based tests for JupyterLab API interactions
>
> Note: Complex frontend logic benefits from tests; simple command registration may not."

**For UI Extensions (Playwright/Galata)**:
> "This extension has visible UI components [list components]. Should I implement Playwright/Galata integration tests for:
> 1. Component rendering verification (screenshot comparison)
> 2. User interaction flows (click handlers, form submissions)
> 3. Cross-browser compatibility
>
> Note: UI tests require CI infrastructure and increase maintenance burden. Recommend only for complex user-facing interactions."

### Test File Structure

Standard JupyterLab extension test structure:

```
extension/
├── jupyterlab_extension_name/
│   └── tests/
│       ├── __init__.py
│       ├── conftest.py          # pytest fixtures
│       ├── test_handlers.py     # API handler tests
│       └── test_core.py         # Core logic tests
├── src/
│   └── __tests__/
│       └── extension.spec.ts    # Jest frontend tests
└── ui-tests/
    ├── playwright.config.js
    ├── tests/
    │   └── extension.spec.ts    # Playwright UI tests
    └── jupyter_server_test_config.py
```

### Test Dependencies

**pyproject.toml** (Python tests):
```toml
[project.optional-dependencies]
test = [
    "pytest>=9.1,<10",
    "pytest-asyncio>=1.4,<2",
    "pytest-cov",  # not installed locally - stays unpinned until it is run
]
```

**package.json** (Frontend tests):
```json
{
  "devDependencies": {
    "@jupyterlab/testing": "^4.6.0",
    "jest": "^29.7.0"
  },
  "scripts": {
    "test": "jest"
  }
}
```

## CI/CD Pre-Commit Checklist

**MANDATORY**: Before committing CI/CD workflows or releasing, verify all items:

### Code Quality
- [ ] Run `jlpm run lint` - fixes formatting issues (prettier, eslint)
- [ ] Run `jlpm run lint:check` - verifies no lint errors remain
- [ ] Commit any formatting changes before pushing

### Wheel Integrity
- [ ] No duplicate paths in wheel - check `pyproject.toml` for conflicting `force-include` entries
- [ ] Build wheel locally: `python -m build`
- [ ] Verify wheel contents: `unzip -l dist/*.whl | grep -i <path>` for suspected duplicates

**Common duplicate path error**:
```
dist/extension-1.0.0-py3-none-any.whl: invalid wheel: Conflicting occurrences of path 'extension/schema/config.schema.json'
```

**Cause**: Both `[tool.hatch.build.targets.wheel.force-include]` and package discovery include the same file.

**Fix**: Remove redundant `force-include` entries if the file is already in the package directory:
```toml
# Remove this if schema/ is inside the package directory
# "jupyterlab_extension/schema" = "jupyterlab_extension/schema"
```

### UI Test Compatibility
- [ ] Activation message present in `src/index.ts`:
  ```typescript
  console.log('JupyterLab extension <extension_name> is activated!');
  ```
- [ ] Message matches exactly what UI test expects in `ui-tests/tests/*.spec.ts`

### Workflow Files
- [ ] Extension name correct in all grep patterns (e.g., `grep -ie "extension_name.*OK"`)
- [ ] Extension name correct in artifact paths
- [ ] `ignore_links` configured for badge URLs in check-links step

### Local Verification
- [ ] `make install` succeeds
- [ ] `jupyter labextension list` shows extension as OK
- [ ] `jupyter server extension list` shows extension as OK (if server extension)
- [ ] `python -m jupyterlab.browser_check` passes

### Final Steps
- [ ] Stage all changes including lint fixes
- [ ] Commit with descriptive message
- [ ] Push and verify CI passes

## CI/CD Workflow Configuration

Complete set of GitHub Actions workflows for JupyterLab extensions using jupyter-releaser.

### build.yml - Main CI Workflow

Runs on every push and PR. Tests build, installation, and optionally Playwright UI tests.

```yaml
name: Build

on:
  push:
    branches: main
  pull_request:
    branches: '*'

jobs:
  build:
    runs-on: ubuntu-latest
    steps:
    - name: Checkout
      uses: actions/checkout@v4

    - name: Base Setup
      uses: jupyterlab/maintainer-tools/.github/actions/base-setup@v1

    - name: Install dependencies
      run: python -m pip install -U "jupyterlab>=4.0.0,<5"

    - name: Lint the extension
      run: |
        set -eux
        jlpm
        jlpm run lint:check

    - name: Build the extension
      run: |
        set -eux
        python -m pip install .[test]
        jupyter server extension list
        jupyter server extension list 2>&1 | grep -ie "jupyterlab_extension_name.*OK"
        jupyter labextension list
        jupyter labextension list 2>&1 | grep -ie "jupyterlab_extension_name.*OK"
        python -m jupyterlab.browser_check

    - name: Package the extension
      run: |
        set -eux
        pip install build
        python -m build
        pip uninstall -y "jupyterlab_extension_name" jupyterlab

    - name: Upload extension packages
      uses: actions/upload-artifact@v4
      with:
        name: extension-artifacts
        path: dist/jupyterlab_extension_name*
        if-no-files-found: error

  test_isolated:
    needs: build
    runs-on: ubuntu-latest
    steps:
    - name: Install Python
      uses: actions/setup-python@v5
      with:
        python-version: '3.10'
        architecture: 'x64'

    - uses: actions/download-artifact@v4
      with:
        name: extension-artifacts

    - name: Install and Test
      run: |
        set -eux
        pip install "jupyterlab>=4.0.0,<5" jupyterlab_extension_name*.whl
        jupyter server extension list
        jupyter server extension list 2>&1 | grep -ie "jupyterlab_extension_name.*OK"
        jupyter labextension list
        jupyter labextension list 2>&1 | grep -ie "jupyterlab_extension_name.*OK"
        python -m jupyterlab.browser_check

  check_links:
    runs-on: ubuntu-latest
    timeout-minutes: 15
    steps:
    - uses: actions/checkout@v4
    - uses: jupyterlab/maintainer-tools/.github/actions/base-setup@v1
    - uses: jupyterlab/maintainer-tools/.github/actions/check-links@v1
      with:
        ignore_links: "https://www.npmjs.com/package/.* https://pepy.tech/.* https://static.pepy.tech/.*"
```

### check-release.yml - Release Verification

Validates the package is ready for release.

```yaml
name: Check Release

on:
  push:
    branches: ["main"]
  pull_request:
    branches: ["main"]

jobs:
  check_release:
    runs-on: ubuntu-latest
    steps:
    - name: Checkout
      uses: actions/checkout@v4

    - name: Base Setup
      uses: jupyterlab/maintainer-tools/.github/actions/base-setup@v1

    - name: Install Dependencies
      run: |
        pip install -e .

    - name: Check Release
      uses: jupyter-server/jupyter_releaser/.github/actions/check-release@v2
      with:
        token: ${{ secrets.GITHUB_TOKEN }}
        steps_to_skip: "build-changelog"
      env:
        RH_SINCE_LAST_STABLE: 'true'
```

### prep-release.yml - Release Preparation

Manual workflow to prepare a release. Creates release PR or commit.

```yaml
name: Prep Release

on:
  workflow_dispatch:
    inputs:
      version_spec:
        description: 'Version Spec'
        default: 'patch'
        required: false
      post_version_spec:
        description: 'Post Version Spec'
        required: false
      branch:
        description: 'The branch to target'
        required: false
      since:
        description: 'Use PRs with activity since this date or git reference'
        required: false
      since_last_stable:
        description: 'Use PRs with activity since the last stable git tag'
        required: false

jobs:
  prep_release:
    runs-on: ubuntu-latest
    steps:
    - name: Checkout
      uses: actions/checkout@v4

    - name: Base Setup
      uses: jupyterlab/maintainer-tools/.github/actions/base-setup@v1

    - name: Prep Release
      uses: jupyter-server/jupyter_releaser/.github/actions/prep-release@v2
      with:
        token: ${{ secrets.GITHUB_TOKEN }}
        version_spec: ${{ github.event.inputs.version_spec }}
        post_version_spec: ${{ github.event.inputs.post_version_spec }}
        branch: ${{ github.event.inputs.branch }}
        since: ${{ github.event.inputs.since }}
        since_last_stable: ${{ github.event.inputs.since_last_stable }}
        steps_to_skip: "build-changelog"
      env:
        RH_SINCE_LAST_STABLE: 'true'
```

### publish-release.yml - Package Publishing

Publishes to npm and PyPI. Requires repository secrets for registry tokens.

```yaml
name: Publish Release

on:
  release:
    types: [published]

jobs:
  publish:
    runs-on: ubuntu-latest
    steps:
    - name: Checkout
      uses: actions/checkout@v4

    - name: Base Setup
      uses: jupyterlab/maintainer-tools/.github/actions/base-setup@v1

    - name: Publish Release
      uses: jupyter-server/jupyter_releaser/.github/actions/publish-release@v2
      with:
        token: ${{ secrets.GITHUB_TOKEN }}
        npm_token: ${{ secrets.NPM_TOKEN }}
        pypi_token: ${{ secrets.PYPI_TOKEN }}
```

### enforce-label.yml - PR Label Enforcement

Ensures PRs have required labels before merging (optional).

```yaml
name: Enforce PR Label

on:
  pull_request:
    types: [labeled, unlabeled, opened, edited, synchronize]

jobs:
  enforce-label:
    runs-on: ubuntu-latest
    steps:
    - name: Check labels
      uses: jupyterlab/maintainer-tools/.github/actions/enforce-label@v1
```

### update-integration-tests.yml - Playwright Snapshot Updates

Updates Playwright visual regression test baselines via PR comment.

```yaml
name: Update Playwright Snapshots

on:
  issue_comment:
    types: [created, edited]

jobs:
  update-snapshots:
    if: ${{ github.event.issue.pull_request && contains(github.event.comment.body, 'please update snapshots') }}
    runs-on: ubuntu-latest
    steps:
    - name: Checkout
      uses: actions/checkout@v4
      with:
        token: ${{ secrets.GITHUB_TOKEN }}

    - name: Base Setup
      uses: jupyterlab/maintainer-tools/.github/actions/base-setup@v1

    - name: Update Snapshots
      uses: jupyterlab/maintainer-tools/.github/actions/update-snapshots@v1
      with:
        github_token: ${{ secrets.GITHUB_TOKEN }}
        test_folder: ui-tests
```

## jupyter-releaser Configuration

jupyter-releaser automates release workflows for Jupyter ecosystem packages. When using direct commit workflow (no PRs), specific configuration is required.

### Problem: Custom Tags Break Changelog Generation

jupyter-releaser uses the most recent git tag as the "since" reference for changelog generation. Custom milestone tags (e.g., `FIX_SCAN_PERFORMANCE`) are detected instead of version tags, causing failures.

**Solution**: Add `RH_SINCE_LAST_STABLE` environment variable to workflows:

```yaml
env:
  RH_SINCE_LAST_STABLE: 'true'
```

This makes jupyter-releaser only consider semantic version tags matching `\d\.\d\.\d$` pattern.

### Problem: No PRs Means No Changelog Activity

jupyter-releaser generates changelog from GitHub PRs using query `repo:owner/repo type:pr`. Direct commits without PRs result in "No activity found" error.

**Solution**: Skip the build-changelog step:

```yaml
- name: Check Release
  uses: jupyter-server/jupyter_releaser/.github/actions/check-release@v2
  with:
    token: ${{ secrets.GITHUB_TOKEN }}
    steps_to_skip: "build-changelog"
  env:
    RH_SINCE_LAST_STABLE: 'true'
```

**Note**: With this configuration, CHANGELOG.md must be manually maintained before releases.

### Valid Steps to Skip

The following step names can be passed to `steps_to_skip`:
- `prep-git` - Git repository preparation
- `bump-version` - Version increment
- `build-changelog` - Changelog generation from PRs
- `draft-changelog` - Draft changelog creation

## Common Caveats

### conda-only Packages

Some Jupyter ecosystem packages are only available via conda, not PyPI:
- `nb_conda_kernels` - conda environment kernel discovery

Do not add conda-only packages to `pyproject.toml` dependencies - CI will fail with "Could not find a version that satisfies the requirement". Document these as optional conda installations in README instead.

### Link Checker Badge URLs

Badge URLs from shields.io, pepy.tech, and npm often fail automated link checking. Configure the check-links action to ignore these:

```yaml
- uses: jupyterlab/maintainer-tools/.github/actions/check-links@v1
  with:
    ignore_links: "https://www.npmjs.com/package/.* https://pepy.tech/.* https://static.pepy.tech/.*"
```

### Browser Check Requirements

The `python -m jupyterlab.browser_check` command requires both server and lab extensions to be properly installed and enabled. Common failures:
- Missing `jupyter_server_config.d/*.json` configuration file
- Incorrect extension name in grep validation patterns
- Missing frontend assets (TypeScript not compiled)

### Optional Dependency Graceful Handling

Extensions that depend on other extensions (e.g., a fix extension for jupyter-server-proxy) must handle missing dependencies gracefully during CI browser checks. The dependency won't be installed in CI, causing API calls to fail with 404.

**Problem**: Extension fetches from dependency's endpoint (e.g., `/server-proxy/servers-info`), gets 404 in CI, throws error, browser check fails.

**Solution**: Return empty/default result on 404 instead of throwing:

```typescript
if (!response.ok) {
  // 404 means dependency not installed - expected in CI
  if (response.status === 404) {
    console.warn('[extension] Dependency not installed (404)');
    return { items: [] };  // Return empty default
  }
  throw new ServerConnection.ResponseError(response);
}
```

This allows the extension to load successfully when the dependency isn't present, which is required for CI browser checks to pass.

### Playwright Test Infrastructure

UI tests with Playwright/Galata require additional setup:
- `ui-tests/jupyter_server_test_config.py` - Server configuration for tests
- `ui-tests/playwright.config.js` - Playwright configuration
- Snapshot baseline images stored in `ui-tests/tests/*.spec.ts-snapshots/`

Snapshot updates can be triggered via PR comment "please update snapshots" if using the update-integration-tests.yml workflow.

### UI Test Activation Message

The copier template generates a UI test that expects a specific activation console message. The extension must log this exact message for the test to pass.

**Required format**: `JupyterLab extension <extension_name> is activated!`

**Example** (`src/index.ts`):
```typescript
activate: async (app: JupyterFrontEnd): Promise<void> => {
  console.log('JupyterLab extension my_extension is activated!');
  // ... rest of activation code
}
```

The UI test in `ui-tests/tests/*.spec.ts` expects this exact message. Always include this standard activation log message - additional debug logging can use a different prefix.

### TypeScript Declaration Errors

Some JupyterLab dependencies have TypeScript declaration issues. Add `skipLibCheck: true` to `tsconfig.json`:

```json
{
  "compilerOptions": {
    "skipLibCheck": true
  }
}
```

### lib0 / TypeScript Version Compatibility

The `yjs` dependency pulls in `lib0` which uses generic `Uint8Array<ArrayBuffer>` in its type declarations starting from version 0.2.x. This syntax requires TypeScript 5.7+ and will fail with `TS2315: Type 'Uint8Array' is not generic` on older versions.

The copier template ships with `"typescript": "~5.5.4"` which is incompatible. Update to `~5.8.0` to match the current JupyterLab ecosystem:

```json
{
  "devDependencies": {
    "typescript": "~5.8.0"
  }
}
```

The `"resolutions": { "lib0": "0.2.111" }` pin in `package.json` does not fix the issue - it is the TypeScript version that must be upgraded. The resolution pin only prevents newer lib0 versions from introducing additional breakage.

### CI dies resolving @jupyterlab/core-meta with "rate limit exceeded"

Symptom - `pip install .` fails during metadata generation, in CI far more often than locally:

```
RuntimeError: Could not resolve @jupyterlab/core-meta for requested version '4.0.x':
not found on the npm registry (No published @jupyterlab/core-meta versions match range '4.0.x')
or in the jupyterlab/jupyterlab GitHub repository (HTTP Error 403: rate limit exceeded)
```

Cause - `jupyter_builder` needs `core.package.json`. `jupyter_builder.core_path._get_installed_core_meta`
looks in `node_modules` first and returns immediately when `@jupyterlab/core-meta` is present. It is not,
because the legacy `@jupyterlab/builder` does not depend on it. `jupyter_builder` then reads the
extension's own `@jupyterlab/builder` range as the version to fetch, so `^4.0.0` becomes the request
`4.0.x`. npm publishes `@jupyterlab/core-meta` only from **4.6.0** upward, so that request can never
match, and every build falls through to the `jupyterlab/jupyterlab` GitHub repository - unauthenticated,
60 requests per hour per IP. `jupyter_builder` sends no token, so on a shared GitHub Actions runner the
403 is a coin flip: two repos with byte-identical configuration build minutes apart and only one
survives. That is why it reads as flaky rather than broken.

Re-running is not a fix - the rate-limit window is hourly, so an immediate retry usually draws the same
exhausted budget.

**Fix - migrate to `@jupyter/builder`.** It depends on `@jupyterlab/core-meta`, so the package lands in
`node_modules`, the lookup short-circuits and no network call happens at all. Four lines plus a lock
refresh:

| `package.json` | legacy | migrated |
|---|---|---|
| devDependency | `"@jupyterlab/builder": "^4.0.0"` | `"@jupyter/builder": "^1.2.0"` |
| `scripts.build:labextension` | `jupyter labextension build .` | `jupyter-builder build .` |
| `scripts.build:labextension:dev` | `jupyter labextension build --development True .` | `jupyter-builder build --development True .` |
| `scripts.watch:labextension` | `jupyter labextension watch .` | `jupyter-builder watch .` |

Then `rm -rf node_modules package-lock.json yarn.lock && npm install && jlpm install`. Verify with
`grep core-meta package-lock.json` - a hit means the network path is gone.

Caveats:

- `@jupyter/builder` bundles `@rspack/core`, not webpack, so emitted assets change and galata snapshot
  baselines may need regenerating; for a theme that is the whole suite
- a `resolutions: { "webpack": ... }` pin carried over from the legacy builder looks vestigial under
  rspack, but that is unconfirmed - leave it until a clean build proves otherwise

### license-webpack-plugin crashes the production build on webpack >= 5.106.1

**Applies to projects still on the legacy `@jupyterlab/builder`.** Migrating to `@jupyter/builder` (above) replaces webpack with rspack and removes this failure mode entirely.

This is a webpack-version incompatibility, NOT a Node-version issue and NOT fixable by changing the `license-webpack-plugin` version. `@jupyterlab/builder` adds a `JSONLicenseWebpackPlugin` (subclass of `license-webpack-plugin`'s `LicenseWebpackPlugin`) to every **production** webpack build. The plugin's `WebpackInnerModuleIterator.getActualFilename` parses module-federation share identifiers with `filename.split('=')[1].trim()`, assuming the shape `provide module (scope) name@version = <request>` (note the `= `). webpack changed that identifier format in `5.106.1`: `ProvideSharedModule.identifier()` now emits `provide module (scope) name@version|<request>` (a `|`, no `=`). So `split('=')[1]` is `undefined` and the build dies with:

```
TypeError: Cannot read properties of undefined (reading 'trim')
  at WebpackInnerModuleIterator.getActualFilename (license-webpack-plugin/dist/WebpackInnerModuleIterator.js)
```

Critical facts learned the hard way:

- **Every published `license-webpack-plugin` carries this bug.** Latest is `4.0.2` (the package is unmaintained); both `2.3.x` and `4.0.2` do the identical `split('=')[1].trim()`. Pinning the plugin to `4.0.2` fixes NOTHING. There is no forward fix in that package.
- **The cutover is exact: webpack `5.106.0` is the last version emitting the parseable `= ` format; `5.106.2` and `5.107.x` use `|` and crash.** Bisected by inspecting `node_modules/webpack/lib/sharing/ProvideSharedModule.js`.
- **It only bites the production build** (`jlpm build:prod` / `jupyter labextension build .` in `mode === 'production'`), which is what `python -m build` runs. The `--development` dev build does not add the license plugin, so `make install` (dev) can pass while `make publish` (prod) fails.
- **`skip-if-exists` masks it.** hatch-jupyter-builder skips the webpack run if `labextension/static/style.js` already exists, so a stale build (or a `make publish` that repackages old JS) hides the crash until a clean-room rebuild - which is why it typically surfaces first in CI.

**Fix** - pin webpack to the last compatible version in BOTH `resolutions` (yarn/jlpm) and `overrides` (npm). The Makefile build runs `npm install` then `jlpm install`, so npm needs `overrides` and yarn needs `resolutions`; CI's `jlpm` + `pip install .[test]` path needs `resolutions`. This sits inside `@jupyterlab/builder`'s `webpack ^5.76.1` range:

```json
{
  "resolutions": {
    "webpack": "5.106.0"
  },
  "overrides": {
    "webpack": "5.106.0"
  }
}
```

Run a clean `rm -rf node_modules package-lock.json yarn.lock` then `npm install && jlpm install`, and a clean `jlpm build:prod` to confirm `webpack 5.106.0 compiled successfully` and `third-party-licenses.json` regenerates. Revisit when `license-webpack-plugin` (or `@jupyterlab/builder`) ships a build that understands the `|` identifier - then the webpack pin can be lifted.

**Do not** pin Node to 22 to "fix" this - the Node version is irrelevant to the crash (the trigger is the webpack identifier string, generated deterministically in JS). And do not bump `license-webpack-plugin` expecting a fix - none exists.

### duplicate chalk@2.4.2 crashes the isolated production build on Node 24+

**Applies to projects still on the legacy `@jupyterlab/builder`.** Migrating to `@jupyter/builder` (above) replaces webpack with rspack and removes this failure mode entirely.

Once the webpack pin above is in place, the production build can surface a SECOND Node-24 transitive break, this time only in the **build-isolation** path (`python -m build` / `pip install .`, i.e. what `make publish` and CI run - not the plain `jlpm build:prod` you test by hand). `@jupyterlab/builder`'s `webpack-plugins.js` imports `duplicate-package-checker-webpack-plugin` at module load, which depends on `chalk@^2.3.0`. When the build-isolation `jlpm install` (jupyterlab's own bundled yarn, a different version than your project jlpm) re-links `node_modules`, it can hoist a **duplicate** `chalk@2.4.2` whose `index.js` ends with:

```
module.exports.default = module.exports; // For TypeScript
```

On Node 24+ that line throws at require time:

```
TypeError: Cannot set property default of #<Chalk> which has only a getter
  at Object.<anonymous> (.../duplicate-package-checker-webpack-plugin/node_modules/chalk/index.js:228)
```

The crash is hoist-order dependent, which is why it bites `python -m build` but a hand-run `jlpm build:prod` on the same checkout can pass - the two installers lay out `node_modules` differently. It is the duplicate copy that breaks; a single hoisted `chalk@2.4.2` loads fine on its own.

**Fix** - dedupe chalk to one modern copy via `resolutions` + `overrides`:

```json
{
  "resolutions": { "chalk": "4.1.2" },
  "overrides":   { "chalk": "4.1.2" }
}
```

`4.1.2` is the version already dominant in a JupyterLab extension tree, has no `module.exports.default` landmine, and is API-compatible with the only calls `duplicate-package-checker-webpack-plugin` makes (`chalk.green.bold`, `chalk.reset`, `chalk.white`, `chalk.white.bold`). After pinning, `find node_modules -path '*node_modules/chalk/package.json'` should report a single `4.1.2`. Always verify the fix with `python -m build` (the isolated path), not just `jlpm build:prod` - the latter can mask the hoist-dependent crash.

### Dependency ranges - tested minor as the floor, next major as the ceiling

Application dependencies in `pyproject.toml` and `package.json` (own deps, dev and test extras, `ui-tests/package.json`) carry one range shape: lower bound at the installed and tested `major.minor`, upper bound at the next major. Python `"jupyter_server>=2.21,<3"`, npm `"@jupyterlab/application": "^4.6.0"` (caret is exactly that range). The floor is read from what is installed - `importlib.metadata.version` and `node_modules/<pkg>/package.json` - never from PyPI or the npm registry: a floor above the installed version is untested, and `make install` would then upgrade the live environment to meet it.

- **Why a floor at all** - `>=2.4` advertises compatibility with versions nobody has run since; the tested minor is the only honest lower bound
- **Why a ceiling** - a new major is a breaking release by definition; `<3` and `^` keep it out until someone tests it
- **Refresh the floors on each release** from the installed versions; do not raise them by hand to the registry's latest
- **Not installed means not pinned** - a test extra that is absent locally (`coverage`, `pytest-cov`) keeps whatever range it has until it is installed and run
- **Exceptions, stated in `package.json`** - `typescript` keeps a tilde (`~5.5.4`): TypeScript minors change type-checking and JupyterLab's own packages tilde-pin it; toolchain transitives (`webpack`, `chalk`, `lib0`) stay exact under `resolutions` + `overrides` per the two caveats below
- **Range edits rewrite both lockfiles** - `jlpm install` and `npm install --package-lock-only` re-resolve every changed entry; commit `package.json`, `package-lock.json` and `yarn.lock` together (see the post-publish caveat below)
- **Run `npm install` before `jlpm install`, never after** - npm rewrites an existing `yarn.lock` in yarn-classic format, which jlpm (yarn berry) then rejects with `This package doesn't seem to be present in your lockfile`; the canonical Makefile keeps that order, a hand-run `npm install --package-lock-only` after `jlpm install` needs one more `jlpm install`

### Why a build that worked for weeks suddenly breaks with no code change

Both failures above share one cause: **`@jupyterlab/builder` declares its build deps with floating `^` ranges** (`webpack: ^5.76.1`, and the transitive `license-webpack-plugin: ^2.3.14`, `chalk: ^2.3.0` etc). If your `package.json` does not pin them, every `npm install` / `jlpm install` re-resolves to the *newest* matching version available that day. A project can build green for weeks and then fail with an identical checkout the moment an upstream transitive ships a breaking patch - here webpack `5.106.1` (identifier format) and the Node-24 chalk crash. A fresh `.nodeenv` / clean `node_modules` makes it worse because it discards the previously-resolved good versions and pulls the latest. The lesson: for a release-critical labextension build, **pin the toolchain** (`resolutions` + `overrides`) so "a fresh install" is reproducible. When a green build inexplicably goes red, first check whether a transitive build dep silently moved: `npm ls webpack license-webpack-plugin chalk` or compare `node_modules/webpack/package.json` version against the last working build.

### After adding resolutions, you MUST commit yarn.lock - not just package-lock.json

Gotcha that keeps CI red even after the pins are correct: the canonical Makefile's `publish` target stages **only `package.json` and `package-lock.json`** in its post-publish commit. But CI (and the hatch build hook) install with **`jlpm`, which reads `yarn.lock`**. If you pin via `resolutions` but commit only the npm lockfile, npm/PyPI get the fixed build while CI's `jlpm install` re-resolves against the stale `yarn.lock` and fails with the original error. Observed directly: a post-publish commit carrying the pinned `package-lock.json` but a stale `yarn.lock` failed CI; the follow-up commit that added `yarn.lock` went green. Always `git add package.json package-lock.json yarn.lock` together when changing pins.

### Syntax Highlighting Without Overriding File Icons

Extensions that add syntax highlighting (e.g. for git, terraform, or other config files) must not call `app.docRegistry.addFileType()`. That method registers file types in the document registry which competes with icon extensions like `jupyterlab_vscode_icons_extension` - the last registration wins, and a file type entry without an icon replaces one that has an icon.

**Correct approach** - use only `languages.addLanguage()` from `IEditorLanguageRegistry`:

```typescript
import { IEditorLanguageRegistry } from '@jupyterlab/codemirror';
import { StreamLanguage, LanguageSupport } from '@codemirror/language';

// In plugin activate:
languages.addLanguage({
  name: 'gitignore',
  displayName: 'Gitignore',
  mime: 'text/x-gitignore',
  extensions: ['.gitignore'],
  filename: /^\.gitignore$/,
  support: new LanguageSupport(StreamLanguage.define(parserMode))
});
```

This registers the MIME type, file extensions, and filename patterns needed for CodeMirror to apply syntax highlighting when a matching file is opened. It does not touch the document registry, so icons set by other extensions remain intact.

**What NOT to do**:

```typescript
// DO NOT register file types for syntax-only extensions
app.docRegistry.addFileType({
  name: 'gitignore',
  mimeTypes: ['text/x-gitignore'],
  extensions: ['.gitignore'],
  fileFormat: 'text',
  contentType: 'file'
  // no icon -> overrides vscode-icons with default icon
});
```

Even without an explicit `icon` property, `addFileType()` creates a file type entry that takes precedence over previously registered entries from icon extensions. Only use `addFileType()` when the extension provides its own icons (like the terraform extension does with `terraformIcon`).

**Regression test** - add a unit test that reads `index.ts` source and asserts no `addFileType` calls exist in code (stripping comments first):

```typescript
it('should not call docRegistry.addFileType in index.ts', () => {
  const indexSource = fs.readFileSync(
    path.resolve(__dirname, '..', 'index.ts'), 'utf-8'
  );
  const codeOnly = indexSource
    .replace(/\/\/.*$/gm, '')
    .replace(/\/\*[\s\S]*?\*\//g, '');
  expect(codeOnly).not.toMatch(/addFileType\s*\(/);
});
```

## Local Development

### Makefile Targets

Standard Makefile targets for JupyterLab extensions:

```makefile
install:
	pip install -e ".[test]"
	jlpm
	jlpm build

build:
	jlpm build

test:
	pytest
	jlpm test

lint:
	jlpm lint:check

publish:
	pip install build twine
	python -m build
	twine upload dist/*
	npm publish
```

### Manual Publish Process

When not using jupyter-releaser automated publishing:

1. Update version in `package.json` and `pyproject.toml`
2. Update `CHANGELOG.md`
3. Commit and push changes
4. Build and publish:
   ```bash
   make publish
   ```
5. Create git tag and GitHub release

## Reference

- [Extension Design System](design-system/extension-design-system.dc.html) - visual design system for controls, layouts and overall styling (renders via bundled `support.js`)
- [design-language.md](design-language.md) - terse text design rules
- [jupyter-releaser documentation](https://jupyter-releaser.readthedocs.io/)
- [jupyter-releaser source](https://github.com/jupyter-server/jupyter_releaser)
- [JupyterLab extension tutorial](https://jupyterlab.readthedocs.io/en/stable/extension/extension_tutorial.html)
- [Galata (Playwright for JupyterLab)](https://github.com/jupyterlab/jupyterlab/tree/main/galata)
