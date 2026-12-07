"""Patch the packed DeepSeek Harness 0.1.5-rc.1 so headless mode waits for goal rounds (E30, 2026-09-15).

The stock headless runner exits at the first idle, which cancels the goal round dsh-goal-round-driver queues at that
idle. The patch adds whenGoalRoundsDone after the first whenIdle: wait while the agent's goal is active and armed,
stop after 60 s without session events. Rebuilt 2026-12-07 after tmp/agent-bench was lost.
Usage: python3 dsh_headless_goal_patch.py tmp/agent-bench/dsh   (the npm install directory; idempotent)
"""
import sys
from pathlib import Path

FILE = Path(sys.argv[1]) / "node_modules/@deepseek-ai/dsh/node_modules/@deepseek-ai/dsh-headless/lib/index.js"
CALL_OLD = "\t\tawait agent.whenIdle();\n\t} finally {\n\t\tstopReasoning();"
CALL_NEW = "\t\tawait agent.whenIdle();\n\t\tawait whenGoalRoundsDone(ctx, agent);\n\t} finally {\n\t\tstopReasoning();"
ANCHOR = "/**\n* Run one task through a freshly created Agent"
FN = """/** Goal-round patch (E30): wait while the goal is active and armed; stop after 60 s without session events. */
async function whenGoalRoundsDone(ctx, agent) {
\tconst goals = ctx.get("goals");
\tlet seq = agent.session.seq;
\tlet quietSince = Date.now();
\tfor (;;) {
\t\tawait agent.whenIdle();
\t\tconst goal = goals?.get(agent);
\t\tif (goal === void 0 || goal.phase !== "active" || goal.activation !== "armed") return;
\t\tif (agent.session.seq !== seq) {
\t\t\tseq = agent.session.seq;
\t\t\tquietSince = Date.now();
\t\t} else if (Date.now() - quietSince > 60000) return;
\t\tawait new Promise((resolve) => setTimeout(resolve, 1000));
\t}
}
"""

src = FILE.read_text()
if "whenGoalRoundsDone" in src:
    print("already patched")
    sys.exit(0)
assert src.count(CALL_OLD) == 1 and src.count(ANCHOR) == 1, "stock dsh-headless layout changed"
FILE.write_text(src.replace(CALL_OLD, CALL_NEW).replace(ANCHOR, FN + ANCHOR))
print("patched", FILE)
