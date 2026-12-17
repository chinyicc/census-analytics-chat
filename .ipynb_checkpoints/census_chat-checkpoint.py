#!/usr/bin/env python3
"""census_chat.py - chat host for the census analytics agent (Phase 6).

Starts from the chat loop of champlain_agent.py (a course file): one model (Qwen3-0.6B + the census LoRA
adapter), one MCP connection to census_mcp_server.py, one conversation history. The agent loop itself
(think -> act -> observe) is census_agent_core.run_agent_turn, the same code the notebook trained with.

    python census_chat.py --model-dir census_agent_ft/qwen3-census-agent-lora --server census_mcp_server.py --knowledge census_schema.md

Commands
  /topic canada|usa|both|auto   fix or release the selected topic
  /topics [refresh]             call list_topics directly: rows and offsets per topic (refresh = re-read Kafka)
  /charts                       list the charts made in this session      /open [n]  open one
  /data                         print the first 10 rows of the last chart's CSV
  /trace on|off                 show or hide every tool call, its arguments and its JSON result
  /stats                        RAM used by the chat (question C3)
  /reset                        clear the conversation history (keeps the topic)
  /help, /exit

Test options (not for the demo): --offline-dir data (CSV instead of Kafka), --fake-model (keyword router
instead of Qwen, to test the host and the server without a model).
"""
import argparse
import asyncio
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

from census_agent_core import (AGENT_SYSTEM_PROMPT, TOPICS, MCPConnection, load_agent_model, mcp_tools_to_chat_tools,
                               run_agent_turn, server_parameters, system_prompt_for, tool_result_text, trim_history)

COMPUTE_TOOLS = ("query_census", "run_linear_regression", "run_kmeans")


# ============================================================================ printing
def source_line(src):
    srcs = src if isinstance(src, list) else [src]
    return "  source: " + "; ".join(f"{s['topic']} offsets {s['offsets'][0]}-{s['offsets'][1]} ({s['source']})"
                                    for s in srcs)


def describe_chart(chart, res):
    """What the host prints after a chart: paths, the numbers of the result, and the Kafka source line."""
    lines = [f"  chart: {chart['chart_path']}", f"  data:  {chart['data_path']}  ({chart['n_points']} points)"]
    kind = res.get("kind")
    if kind == "linreg":
        lines.append(f"  equation: {res['equation']}")
        lines.append(f"  R² train {res['r2_train']:.3f} | R² test {res['r2_test']:.3f} | RMSE test {res['rmse_test']:,.2f}"
                     f" | n_train {res['n_train']}, n_test {res['n_test']}, rows dropped {res['n_dropped']}")
    elif kind == "kmeans":
        lines.append(f"  k = {res['k']}{' (elbow)' if res.get('k_auto') else ''} | cluster sizes "
                     + ", ".join(f"{c}: {n}" for c, n in res["cluster_sizes"].items()) + f" | inertia {res['inertia']}")
        feats = res["features"]
        lines.append("  centroids (original units):")
        lines.append("    cluster " + " ".join(f"{f[:24]:>24}" for f in feats))
        for c in res["centroids"]:
            lines.append(f"    {c['cluster']:>7} " + " ".join(f"{c[f]:>24,.2f}" for f in feats))
    elif res.get("rows"):
        lines.append(f"  {res['agg']} of {res['metric']} ({res.get('unit', '')}) by {res['group_by']}:")
        for r in res["rows"][:10]:
            lines.append(f"    {r['group']:<26} {r['country']:<7} {r['value']:>14,.2f}   n={r['n']}")
    if res.get("source"):
        lines.append(source_line(res["source"]))
    return "\n".join(lines)


def open_file(path):
    try:
        if sys.platform.startswith("win"):
            os.startfile(path)                                    # noqa: Windows only
        elif sys.platform == "darwin":
            subprocess.Popen(["open", path])
        else:
            subprocess.Popen(["xdg-open", path], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return True
    except (OSError, AttributeError):
        return False


# ============================================================================ test-only fake model
class FakeModel:
    """Keyword router that writes Qwen-style <tool_call> text. ONLY to test the host and the server."""
    WORDS = [("immigr", "pct_foreign_born"), ("foreign", "pct_foreign_born"), ("unemploy", "unemployment_rate"),
             ("senior", "pct_age_65_plus"), ("educat", "pct_bachelor_or_higher"), ("income", "median_household_income_usd"),
             ("density", "pop_density"), ("household size", "avg_household_size"), ("age", "median_age")]

    @staticmethod
    def call(name, args):
        return "<tool_call>\n" + json.dumps({"name": name, "arguments": args}) + "\n</tool_call>"

    def __call__(self, messages):
        last = messages[-1]
        user = next(m["content"] for m in reversed(messages) if m["role"] == "user")
        t = user.lower()
        chart = next((c for w, c in [("box", "box"), ("hist", "histogram"), ("scatter", "scatter"), ("heat", "heatmap"),
                                     ("regression", "regression"), ("bar", "bar")] if w in t), None)
        if last["role"] == "tool":
            res = json.loads(last["content"])
            if "error" in res:
                m = re.search(r"allowed_charts: ([\w, ]+)", res["error"])
                prev = json.loads(messages[-2]["content"].split("\n")[1])["arguments"]
                if m and prev.get("dataset_id"):
                    return self.call("plot_chart", {"dataset_id": prev["dataset_id"],
                                                    "chart_type": m.group(1).split(",")[0].strip()})
                return "Sorry: " + res["error"]
            if "allowed_charts" in res:
                c = chart if chart in res["allowed_charts"] else (chart or res["allowed_charts"][0])
                return self.call("plot_chart", {"dataset_id": res["dataset_id"], "chart_type": c})
            if res.get("status") == "chart saved":
                return f"Done: a {res['chart_type']} chart of {res['n_points']} points."
            if "topics" in res:
                return "; ".join(f"{x['topic']}: {x['rows']} rows" for x in res["topics"])
        if t.startswith("now as") or "instead" in t or t.startswith("now show"):
            ids = [json.loads(m["content"]).get("dataset_id") for m in messages if m["role"] == "tool"
                   and '"allowed_charts"' in m["content"]]
            return self.call("plot_chart", {"dataset_id": ids[-1], "chart_type": chart or "box"})
        if " mean" in t and "what" in t:
            return "That column is described in census_schema.md."
        if "topic" in t or "data do you have" in t:
            return self.call("list_topics", {})
        if any(w in t for w in ("compare", "both", " vs")):
            topic = "both"
        elif any(w in t for w in ("canad", "province")):
            topic = "canada"
        elif any(w in t for w in ("us ", "usa", "state", "count", "american")):
            topic = "usa"
        else:
            m = re.search(r"Selected topic: (\w+)", messages[0]["content"])
            topic = m.group(1) if m else "both"
        mets = [c for w, c in self.WORDS if w in t]
        mets = list(dict.fromkeys(mets)) or ["median_age"]
        if any(w in t for w in ("cluster", "group", "segment", "types of")):
            k = re.search(r"\b(\d)\b", t)
            feats = mets if len(mets) >= 2 else mets + ["median_household_income_usd"]
            return self.call("run_kmeans", {"topic": topic, "features": feats[:4], "k": int(k.group(1)) if k else "auto"})
        if any(w in t for w in ("predict", "explain", "relationship", "depend", "effect")):
            target = mets[-1] if len(mets) > 1 else "median_household_income_usd"
            feats = [m for m in mets if m != target] or ["pct_bachelor_or_higher"]
            return self.call("run_linear_regression", {"topic": topic, "target": target, "features": feats})
        return self.call("query_census", {"topic": topic, "metric": mets[0], "group_by": "region", "agg": "mean"})


# ============================================================================ the chat
class CensusChat:
    def __init__(self, args, model, tokenizer, base_prompt, generate_fn=None):
        self.args, self.model, self.tokenizer, self.base_prompt = args, model, tokenizer, base_prompt
        self.generate_fn = generate_fn
        self.topic = "auto"
        self.trace = args.trace
        self.history = []                 # the conversation, without the system message
        self.charts = []                  # every chart made in this session
        self.results = {}                 # dataset_id -> full result of the computing tool
        self.conn, self.tools = None, None

    def log(self, msg):
        if self.trace:
            print(msg, flush=True)

    async def start(self):
        self.conn = MCPConnection(server_parameters(self.args.server, self.args.knowledge, self.args.charts_dir,
                                                    self.args.bootstrap_servers, self.args.offline_dir))
        await self.conn.connect()
        self.tools = mcp_tools_to_chat_tools(self.conn.mcp_tools)

    async def ask(self, text):
        t0 = time.time()
        messages = [{"role": "system", "content": system_prompt_for(self.topic, self.base_prompt)}] + self.history
        messages = trim_history(messages + [{"role": "user", "content": text}], self.args.history_turns)
        answer, _, steps = await run_agent_turn(
            self.conn.session, self.model, self.tokenizer, self.tools, messages, max_steps=self.args.max_steps,
            max_tool_calls=4, max_new_tokens=self.args.max_new_tokens, trace=self.log, generate_fn=self.generate_fn)
        self.history = messages[1:]

        used_topic, reports = None, []
        for s in steps:
            if s["type"] != "tool":
                continue
            try:
                full = json.loads(s["full_result"])
            except json.JSONDecodeError:
                continue
            if s["name"] in COMPUTE_TOOLS and "dataset_id" in full:
                self.results[full["dataset_id"]] = full
                used_topic = used_topic or full.get("topic")
            if s["name"] == "plot_chart" and full.get("chart_path"):
                res = self.results.get(full["dataset_id"], {})
                used_topic = used_topic or res.get("topic")
                self.charts.append(full)
                reports.append(describe_chart(full, res))
            if s["name"] == "list_topics" and "topics" in full:
                used_topic = used_topic or "both"
        print(f"[topic: {used_topic or (self.topic if self.topic != 'auto' else 'none (no tool)')}]")
        print(f"agent: {answer}")
        for r in reports:
            print(r)
            if self.args.open:
                open_file(self.charts[-1]["chart_path"])
        n_tools = sum(s["type"] == "tool" for s in steps)
        print(f"({time.time() - t0:.1f} s, {n_tools} tool call{'s' if n_tools != 1 else ''})")

    async def command(self, line):
        parts = line.split()
        cmd = parts[0].lower()
        if cmd in ("/exit", "/quit"):
            return False
        if cmd == "/topic":
            if len(parts) == 2 and parts[1] in TOPICS + ("auto",):
                self.topic = parts[1]
                print(f"selected topic: {self.topic}")
            else:
                print("usage: /topic canada|usa|both|auto")
        elif cmd == "/topics":
            refresh = len(parts) > 1 and parts[1] == "refresh"
            res = json.loads(tool_result_text(await self.conn.session.call_tool("list_topics", {"refresh": refresh}), None))
            if "error" in res:
                print("error:", res["error"])
            for t in res.get("topics", []):
                print(f"  {t['topic']:<14} rows {t['rows']:>4}  offsets {t['offsets'][0]}-{t['offsets'][1]}  "
                      f"messages read {t['messages_read']}  duplicates removed {t['duplicates_removed']}  "
                      f"source {t['source']}  loaded {t['loaded_at']}")
        elif cmd == "/charts":
            if not self.charts:
                print("no charts yet")
            for i, c in enumerate(self.charts, 1):
                print(f"  {i}. {c['chart_path']}  ({c['chart_type']}, {c['dataset_id']}, {c['n_points']} points)")
        elif cmd == "/open":
            if self.charts:
                n = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else len(self.charts)
                path = self.charts[max(1, min(n, len(self.charts))) - 1]["chart_path"]
                print(("opened " if open_file(path) else "open it yourself: ") + path)
            else:
                print("no charts yet")
        elif cmd == "/data":
            if not self.charts:
                print("no chart yet")
            else:
                import pandas as pd
                path = self.charts[-1]["data_path"]
                print(f"first 10 rows of {path}:")
                print(pd.read_csv(path).head(10).to_string(index=False))
        elif cmd == "/stats":                                    # C3: memory of this program
            try:
                import psutil
                rss = psutil.Process().memory_info().rss / 2**20
                print(f"RAM used by the chat (model + host): {rss:,.0f} MB")
            except ImportError:
                print("pip install psutil, or look at the python process in Task Manager")
        elif cmd == "/trace":
            self.trace = len(parts) == 2 and parts[1] == "on"
            print(f"trace {'on' if self.trace else 'off'}")
        elif cmd == "/reset":
            self.history = []
            print(f"conversation cleared (topic stays: {self.topic})")
        else:
            print(__doc__.split("Commands")[1].split("Test options")[0].rstrip())
        return True


async def chat(args, model, tokenizer, base_prompt, generate_fn=None):
    c = CensusChat(args, model, tokenizer, base_prompt, generate_fn)
    await c.start()
    print(f"Connected to the MCP server. Tools: {', '.join(t.name for t in c.conn.mcp_tools)}")
    pending = [args.question] if args.question else []
    if args.script:
        pending += [l.rstrip("\n") for l in open(args.script, encoding="utf-8") if l.strip() and not l.startswith("#")]
    if not args.once:
        print("Census Analytics Chat. Ask a question, or type /help. /exit to quit.")
    try:
        while True:
            if pending:
                line = pending.pop(0)
                print(f"\nyou: {line}")
            elif args.once or args.script:
                break
            else:
                try:
                    line = await asyncio.to_thread(input, "\nyou: ")
                except (EOFError, KeyboardInterrupt):
                    break
            line = line.strip()
            if not line:
                continue
            if line.startswith("/"):
                if not await c.command(line):
                    break
                continue
            try:
                await c.ask(line)
            except Exception as exc:                                  # noqa: BLE001
                print(f"agent: I could not complete that request ({type(exc).__name__}: {exc})")
            if args.once:
                break
    finally:
        await c.conn.close()
    print("Goodbye.")


def parse_args():
    p = argparse.ArgumentParser(description="Census analytics chat: fine-tuned Qwen3 + MCP + Kafka.")
    p.add_argument("--model-dir", type=Path, default=Path("census_agent_ft") / "qwen3-census-agent-lora")
    p.add_argument("--server", type=Path, default=Path("census_mcp_server.py"))
    p.add_argument("--knowledge", type=Path, default=Path("census_schema.md"))
    p.add_argument("--charts-dir", type=Path, default=Path("charts"))
    p.add_argument("--bootstrap-servers", default="localhost:9092")
    p.add_argument("-q", "--question", help="a first message")
    p.add_argument("--once", action="store_true", help="answer -q and exit")
    p.add_argument("--script", help="run the messages of a text file (one per line), then exit")
    p.add_argument("--trace", action="store_true", help="start with /trace on")
    p.add_argument("--open", action="store_true", help="open each new chart")
    p.add_argument("--history-turns", type=int, default=3)
    p.add_argument("--max-steps", type=int, default=6)
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--threads", type=int, default=os.cpu_count() or 4)
    p.add_argument("--offline-dir", default=None, help="TEST ONLY: the server reads the CSVs instead of Kafka")
    p.add_argument("--fake-model", action="store_true", help="TEST ONLY: keyword router instead of the model")
    return p.parse_args()


def main():
    try:                                   # Windows: keep ² and · printable, also when the output goes to a file
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass
    args = parse_args()
    if args.fake_model:
        print("WARNING: --fake-model is a keyword router for testing, not the trained agent.")
        model, tokenizer, base_prompt, fake = None, None, AGENT_SYSTEM_PROMPT, FakeModel()
    else:
        if not (args.model_dir / "adapter_config.json").exists() and not (args.model_dir / "config.json").exists():
            sys.exit(f"Error: no model in {args.model_dir}. Run Census_MCP_Agent.ipynb first, or pass --model-dir.")
        t0 = time.time()
        print(f"Loading {args.model_dir} on CPU ...", flush=True)
        model, tokenizer, info, kind = load_agent_model(args.model_dir, args.threads)
        base_prompt = info.get("agent_system_prompt", AGENT_SYSTEM_PROMPT)
        print(f"Loaded {kind} in {time.time() - t0:.0f}s.")
        fake = None
    asyncio.run(chat(args, model, tokenizer, base_prompt, generate_fn=fake))


if __name__ == "__main__":
    main()
