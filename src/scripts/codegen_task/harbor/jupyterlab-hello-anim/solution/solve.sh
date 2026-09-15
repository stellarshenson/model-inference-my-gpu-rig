#!/bin/bash
# Reference solution for Harbor's oracle agent: proves the task can be passed offline with copier, the stored template and
# the cached package set
set -e
P=/app/jupyterlab-hello-anim
/opt/venv/bin/copier copy --trust --defaults --data labextension_name=jupyterlab-hello-anim --data python_name=jupyterlab_hello_anim \
  --data author_name=Benchmark --data repository=https://github.com/example/jupyterlab-hello-anim /opt/extension-template "$P"
cd "$P"
# The template pins typescript ~5.5.4, which the current JupyterLab 4 type definitions do not compile with (NOTES.md)
jlpm add @jupyterlab/apputils@^4.0.0 @jupyterlab/launcher@^4.0.0 @lumino/widgets@^2.1.0
jlpm add -D typescript@~5.8.0

cat > src/index.ts <<'EOF'
import { JupyterFrontEnd, JupyterFrontEndPlugin } from '@jupyterlab/application';
import { MainAreaWidget } from '@jupyterlab/apputils';
import { ILauncher } from '@jupyterlab/launcher';
import { Widget } from '@lumino/widgets';

const COMMAND = 'hello-anim:open';

function createGreeting(): Widget {
  const content = new Widget();
  content.addClass('jp-HelloAnim');
  const text = document.createElement('div');
  text.className = 'jp-HelloAnim-text';
  Array.from('Hello, World!').forEach((ch, i) => {
    const span = document.createElement('span');
    span.textContent = ch === ' ' ? ' ' : ch;
    span.style.animationDelay = `${i * 80}ms`;
    text.appendChild(span);
  });
  content.node.appendChild(text);
  return content;
}

const plugin: JupyterFrontEndPlugin<void> = {
  id: 'jupyterlab-hello-anim:plugin',
  description: 'Animated Hello, World! greeting',
  autoStart: true,
  optional: [ILauncher],
  activate: (app: JupyterFrontEnd, launcher: ILauncher | null) => {
    console.log('JupyterLab extension jupyterlab-hello-anim is activated!');
    app.commands.addCommand(COMMAND, {
      label: 'Hello Animation',
      execute: () => {
        const widget = new MainAreaWidget({ content: createGreeting() });
        widget.id = `hello-anim-${Date.now()}`;
        widget.title.label = 'Hello Animation';
        widget.title.closable = true;
        app.shell.add(widget, 'main');
      }
    });
    if (launcher) {
      launcher.add({ command: COMMAND, category: 'Other' });
    }
  }
};

export default plugin;
EOF

cat > style/base.css <<'EOF'
.jp-HelloAnim {
  display: flex;
  align-items: center;
  justify-content: center;
  height: 100%;
  background: linear-gradient(120deg, #1e3c72, #2a5298, #6a3093, #1e3c72);
  background-size: 300% 300%;
  animation: jp-HelloAnim-gradient 12s ease infinite;
}

.jp-HelloAnim-text {
  font-size: 3rem;
  font-weight: 700;
  color: #fff;
}

.jp-HelloAnim-text span {
  display: inline-block;
  opacity: 0;
  animation: jp-HelloAnim-bounce 0.6s ease-out forwards;
}

@keyframes jp-HelloAnim-gradient {
  0% { background-position: 0% 50%; }
  50% { background-position: 100% 50%; }
  100% { background-position: 0% 50%; }
}

@keyframes jp-HelloAnim-bounce {
  0% { opacity: 0; transform: translateY(-1em); }
  60% { opacity: 1; transform: translateY(0.2em); }
  100% { opacity: 1; transform: translateY(0); }
}

@media (prefers-reduced-motion: reduce) {
  .jp-HelloAnim,
  .jp-HelloAnim-text span {
    animation: none;
    opacity: 1;
  }
}
EOF

jlpm install
jlpm build
