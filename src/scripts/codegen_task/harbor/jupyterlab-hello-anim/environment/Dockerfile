FROM node:22-bookworm
RUN apt-get update && apt-get install -y --no-install-recommends python3 python3-venv tmux && rm -rf /var/lib/apt/lists/*
RUN python3 -m venv /opt/venv && /opt/venv/bin/pip install --no-cache-dir "jupyterlab>=4.4,<5" hatchling hatch-nodejs-version "hatch-jupyter-builder>=0.9"
ENV PATH="/opt/venv/bin:${PATH}"
# The task container has no internet access: a local npm registry, filled here while the build has access,
# serves the extension template's packages at run time
RUN npm install -g verdaccio@6.10.3
ENV YARN_NPM_REGISTRY_SERVER=http://127.0.0.1:4873 \
    YARN_UNSAFE_HTTP_WHITELIST=127.0.0.1 \
    NPM_CONFIG_REGISTRY=http://127.0.0.1:4873/ \
    JPBLD_NPM_URL=http://127.0.0.1:4873
COPY registry/ /opt/registry/
RUN sh /opt/registry/seed.sh
ENTRYPOINT ["sh", "/opt/registry/start.sh"]
WORKDIR /app
COPY app/ /app/
# Scaffolding: copier and the JupyterLab extension template, cloned here because the task container cannot reach GitHub
RUN /opt/venv/bin/pip install --no-cache-dir copier==9.18.2 jinja2-time==0.2.0 && \
    git clone --depth 1 --branch v4.6.5 https://github.com/jupyterlab/extension-template /opt/extension-template
