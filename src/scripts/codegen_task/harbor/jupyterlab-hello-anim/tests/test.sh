#!/bin/bash
# Verifier: a clean install and build of the agent's extension, plus the fixed static checklist of the
# single-shot benchmark; reward 1 only when the build passes and all five checks pass
P=/app/jupyterlab-hello-anim
mkdir -p /logs/verifier
build=1
if [ -d "$P" ]; then
  # Keep the agent's project for review; Harbor copies /logs/verifier out of the container
  mkdir -p /logs/verifier/project && tar -C "$P" --exclude=node_modules --exclude=.yarn -cf - . | tar -C /logs/verifier/project -xf -
  # tsconfig.tsbuildinfo goes with lib: an incremental tsc that still finds it emits nothing into the emptied lib
  (cd "$P" && rm -rf node_modules lib tsconfig.tsbuildinfo jupyterlab_hello_anim/labextension && jlpm install && jlpm build) > /logs/verifier/build.log 2>&1
  build=$?
fi
python3 - "$P" "$build" <<'PY'
import json, sys
from pathlib import Path
p, build = Path(sys.argv[1]), int(sys.argv[2])
read = lambda rel: (p / rel).read_text(errors="replace") if (p / rel).is_file() else ""
try:
    pkg_ok = "jupyterlab" in json.loads(read("package.json"))
except ValueError:
    pkg_ok = False
css = read("style/base.css") + read("style/index.css")
checks = {"package_json_valid": pkg_ok, "pyproject_toml": (p / "pyproject.toml").is_file(),
          "index_ts_plugin": "JupyterFrontEndPlugin" in read("src/index.ts"),
          "css_keyframes": "@keyframes" in css, "reduced_motion": "prefers-reduced-motion" in css}
passed = build == 0 and all(checks.values())
Path("/logs/verifier/reward.json").write_text(json.dumps({"reward": int(passed), "build_ok": build == 0, **checks}))
Path("/logs/verifier/reward.txt").write_text(f"{int(passed)}\n")
print(json.dumps({"build_exit": build, **checks}))
PY
