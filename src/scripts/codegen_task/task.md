Create a minimal JupyterLab 4 frontend extension.

- Python package `jupyterlab_hello_anim`, npm package `jupyterlab-hello-anim`
- On activation register a command `hello-anim:open` and a launcher item that opens a main-area widget showing "Hello, World!"
- Animate the greeting with CSS `@keyframes` only: the letters fade and bounce in one after another, and the background gradient shifts slowly; honour `prefers-reduced-motion`
- Follow the conventions in the project notes

Print every file of the extension and nothing else, each in exactly this form:

=== FILE: <relative/path> ===
<full file content>
=== END FILE ===

Include at least: package.json, pyproject.toml, install.json, tsconfig.json, src/index.ts, style/index.css, style/base.css, style/index.js, README.md, jupyterlab_hello_anim/__init__.py
