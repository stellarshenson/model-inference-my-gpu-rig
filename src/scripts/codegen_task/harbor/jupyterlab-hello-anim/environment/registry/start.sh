#!/bin/sh
# Container entrypoint: serves the npm packages stored at image build time on 127.0.0.1:4873, because the
# task container has no internet access, then runs the container command
verdaccio --config /opt/registry/config-offline.yaml --listen 127.0.0.1:4873 > /var/log/registry.log 2>&1 &
exec docker-entrypoint.sh "$@"
