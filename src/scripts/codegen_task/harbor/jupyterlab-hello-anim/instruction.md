Create a minimal JupyterLab 4 frontend extension in `/app/jupyterlab-hello-anim`.

- Scaffold the project with copier from the JupyterLab extension template, then change the generated files; the template (release v4.6.5 of `https://github.com/jupyterlab/extension-template`) is stored at `/opt/extension-template`, and the terminal cannot answer copier's interactive questions, so run it with the answers given:
  `/opt/venv/bin/copier copy --trust --defaults --data labextension_name=jupyterlab-hello-anim --data python_name=jupyterlab_hello_anim --data author_name=Benchmark --data repository=https://github.com/example/jupyterlab-hello-anim /opt/extension-template /app/jupyterlab-hello-anim`
- Python package `jupyterlab_hello_anim`, npm package `jupyterlab-hello-anim`
- On activation register a command `hello-anim:open` and a launcher item that opens a main-area widget showing "Hello, World!"
- Animate the greeting with CSS `@keyframes` only: the letters fade and bounce in one after another, and the background gradient shifts slowly; honour `prefers-reduced-motion`
- Follow the conventions in `/app/NOTES.md`
- The project must contain at least: package.json, pyproject.toml, install.json, tsconfig.json, src/index.ts, style/index.css, style/base.css, style/index.js, README.md, jupyterlab_hello_anim/__init__.py

The container has no internet access. A local npm registry at `http://127.0.0.1:4873` serves the packages of the JupyterLab extension template (JupyterLab 4 packages, `@jupyter/builder`, TypeScript, and the template's lint and test tooling); `jlpm` and `npm` already use it, and packages outside that set cannot be installed.

Run `jlpm install` and `jlpm build` in `/app/jupyterlab-hello-anim` and fix every error until the build passes. The task is complete when `jlpm build` exits with status 0. There is no turn limit: keep working until that is true, then announce that you are finished; do not announce it before.
