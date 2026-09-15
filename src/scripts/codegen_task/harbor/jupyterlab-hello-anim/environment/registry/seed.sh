#!/bin/sh
# Fills the registry storage at image build time, when the build has internet access: installs the
# dependency set of the JupyterLab extension template (plus alternative TypeScript and pin ranges) through the
# proxying registry, which stores every packument and tarball it serves
set -e
verdaccio --config /opt/registry/config-build.yaml --listen 127.0.0.1:4873 > /tmp/registry-seed.log 2>&1 &
pid=$!
timeout 60 sh -c 'until curl -sf http://127.0.0.1:4873/-/ping > /dev/null; do sleep 1; done'
mkdir -p /tmp/seed
cp /opt/registry/seed-package.json /tmp/seed/package.json
cd /tmp/seed
YARN_NODE_LINKER=node-modules jlpm install
kill $pid
cd /
rm -rf /tmp/seed
