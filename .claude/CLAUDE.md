# gpu-benchmark - project instructions

## No Claude Code sessions in other folders

Do not start Claude Code sessions outside the current session: no `claude`, `claude -p` or launcher run (`.claude/skills/my-gpu/scripts/claude-*.sh` included) from a subfolder, `tmp/` or a scratch folder. Every such run leaves a session folder under `~/.claude/projects/<encoded folder>/` that the Star Colonel has to remove by hand.

- **Delegate inside this session** - run multi-step or long work as a dynamic workflow (the `Workflow` tool) or as `Agent` subagents; both stay tied to this session
- **A test that needs a real Claude Code client** (for example checking a local-model launcher) - ask first, name the folder it will run in, and delete its `~/.claude/projects/<encoded folder>/` afterwards
