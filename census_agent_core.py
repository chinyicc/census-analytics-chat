#!/usr/bin/env python3
"""census_agent_core.py - the agent code shared by Census_MCP_Agent.ipynb and census_chat.py.

Adapted from champlain_agent.py (a course file): the same load_agent_model, render_agent_prompt,
generate_text, parse_tool_calls, run_agent_turn (think -> act -> observe), trim_history and
MCPConnection. What changed for the census project:
  * AGENT_SYSTEM_PROMPT + system_prompt_for(topic): the selected topic is one line of the system message
  * model_view: the model never sees chart_path / data_path / source offsets (the host prints them)
  * run_agent_turn: at most 4 tool calls per message; after one failed retry the answer is
    "I could not complete that request."
  * server_parameters: the census server's flags (--knowledge, --charts-dir, --bootstrap-servers, --offline-dir)
The notebook imports everything from here, so training and the chat use exactly the same code.
"""
import asyncio
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# ============================================================================ system prompt
AGENT_SYSTEM_PROMPT = (
    "You are a census analytics assistant. Data: Kafka topics census.canada (Canadian census divisions, "
    "provinces) and census.usa (US counties, states); synthetic practice data.\n"
    "Tools: compare / average / top / which region -> query_census. predict / explain / relationship / "
    "effect of -> run_linear_regression. group / cluster / segment / similar -> run_kmeans. Then call "
    "plot_chart with the dataset_id. Which data is available -> list_topics. What a column means -> answer "
    "from the columns below, with no tool.\n"
    "Topic: Canadian / provinces -> canada; US / states / counties -> usa; compare / both / vs -> both. "
    "With both, use median_household_income_usd for income. A follow-up like \"now as a box plot\" reuses the "
    "same dataset_id. If a chart is refused, pick one from allowed_charts. After the chart, answer in 1-2 "
    "sentences with the key numbers (R² on the test set for a regression; k and the cluster sizes for KMeans).\n"
    "Columns: population (persons); land_area_km2 (km²); pop_density (people per km²); median_age (years); "
    "pct_age_65_plus (% aged 65+); median_household_income (CAD or USD); median_household_income_usd (USD, "
    "Canada converted at 1.3415 CAD per USD); pct_bachelor_or_higher (% of adults with a bachelor's degree, "
    "Canada ages 25-64, USA 25+); unemployment_rate (% of the labour force, Canada 15+, USA 16+); "
    "avg_household_size (persons); pct_foreign_born (% born outside the country)."
)
TOPICS = ("canada", "usa", "both")


def system_prompt_for(topic="auto", base=AGENT_SYSTEM_PROMPT):
    """The selected topic reaches the model as one extra line of the system message."""
    if topic in TOPICS:
        return base + f"\nSelected topic: {topic}. Use topic=\"{topic}\" unless the person names another country."
    return base


# ============================================================================ model
def load_agent_model(model_dir, threads=None):
    """Load a LoRA adapter folder (merged on load) or a full model folder, for CPU inference."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if threads:
        torch.set_num_threads(threads)
    model_dir = Path(model_dir)
    info_file = model_dir / "training_info.json"
    info = json.loads(info_file.read_text()) if info_file.exists() else {}
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    if (model_dir / "adapter_config.json").exists():          # LoRA adapter: base model + adapter
        from peft import PeftModel
        base_name = info.get("base_model") or json.loads((model_dir / "adapter_config.json").read_text())[
            "base_model_name_or_path"]
        base = AutoModelForCausalLM.from_pretrained(base_name, dtype=torch.float32)
        model = PeftModel.from_pretrained(base, model_dir).merge_and_unload()
        kind = "LoRA adapter on " + base_name
    else:                                                       # a complete (fully fine-tuned) model
        model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.float32)
        kind = "full model"
    model.eval()
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return model, tokenizer, info, kind


# ============================================================================ tools format
MAX_TOOL_RESULT_CHARS = 2000      # long tool results are cut so they do not flood the context window
HIDDEN_KEYS = ("chart_path", "data_path", "source", "centroids_z", "loaded_at", "n_rows_used", "equation")


def _strip_titles(schema):
    """MCP schemas carry 'title' fields the model does not need; removing them saves prompt tokens."""
    if isinstance(schema, dict):
        return {k: _strip_titles(v) for k, v in schema.items() if k != "title"}
    if isinstance(schema, list):
        return [_strip_titles(v) for v in schema]
    return schema


def mcp_tools_to_chat_tools(mcp_tools):
    """Convert MCP tool definitions to the function-calling format used by chat templates."""
    chat_tools = []
    for tool in mcp_tools:
        schema = getattr(tool, "input_schema", None) or getattr(tool, "inputSchema", None) or {}
        chat_tools.append({"type": "function", "function": {
            "name": tool.name, "description": tool.description or "", "parameters": _strip_titles(schema)}})
    return chat_tools


def tool_result_text(result, limit=MAX_TOOL_RESULT_CHARS):
    """Join the text parts of an MCP CallToolResult (works with MCP SDK 1.x and 2.x), cut to `limit` chars."""
    is_error = getattr(result, "is_error", None)
    if is_error is None:
        is_error = getattr(result, "isError", False)
    text = "\n".join(getattr(c, "text", "") for c in result.content if getattr(c, "type", "") == "text")
    if is_error:
        text = json.dumps({"error": text})
    return text if limit is None else text[:limit]


def model_view(full_text):
    """The part of a tool result the model sees: no file paths, no provenance, short lists.

    The host keeps the full result and prints the chart path, the data path and the Kafka offsets itself.
    The same function is used when recording training data, so training and inference look identical.
    """
    try:
        data = json.loads(full_text)
    except json.JSONDecodeError:
        return full_text[:MAX_TOOL_RESULT_CHARS]
    if not isinstance(data, dict) or "error" in data:
        return full_text[:MAX_TOOL_RESULT_CHARS]
    view = {k: v for k, v in data.items() if k not in HIDDEN_KEYS}
    if "chart_path" in data:
        view = {"status": "chart saved", **view}
    if "topics" in view:                                   # list_topics: no column list, no timestamps
        view["topics"] = [{"topic": t["topic"], "rows": t["rows"], "offsets": t["offsets"]} for t in view["topics"]]
    return json.dumps(view, ensure_ascii=False)[:MAX_TOOL_RESULT_CHARS]


# ============================================================================ generation
def render_agent_prompt(tokenizer, messages, tools):
    """Chat template with the tool definitions and the opening of the assistant turn (thinking off)."""
    return tokenizer.apply_chat_template(messages, tools=tools, tokenize=False,
                                         add_generation_prompt=True, enable_thinking=False)


def generate_text(model, tokenizer, prompt, max_new_tokens=320, temperature=0.0, stop_event=None):
    """Greedy (or sampled) generation. Setting `stop_event` (a threading.Event) stops it at the next token."""
    import torch
    from transformers import StoppingCriteria, StoppingCriteriaList

    class StopOnEvent(StoppingCriteria):
        def __call__(self, input_ids, scores, **kwargs):
            return torch.full((input_ids.shape[0],), bool(stop_event and stop_event.is_set()), dtype=torch.bool)

    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
    vocab = tokenizer.get_vocab()
    end_ids = [tokenizer.convert_tokens_to_ids("<|im_end|>")] if "<|im_end|>" in vocab else []
    sampling = dict(do_sample=True, temperature=temperature, top_p=0.9) if temperature > 0 else dict(do_sample=False)
    with torch.inference_mode():
        output = model.generate(**inputs, max_new_tokens=max_new_tokens, use_cache=True,
                                eos_token_id=end_ids + [tokenizer.eos_token_id],
                                pad_token_id=tokenizer.pad_token_id,
                                stopping_criteria=StoppingCriteriaList([StopOnEvent()]), **sampling)
    text = tokenizer.decode(output[0, inputs["input_ids"].shape[1]:], skip_special_tokens=False)
    for marker in ("<|im_end|>", tokenizer.eos_token or "<|endoftext|>"):
        text = text.split(marker)[0]
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*(?:</tool_call>|$)", re.DOTALL)


def call_text(name, arguments):
    """How Qwen3 writes a tool call (used to record training conversations)."""
    return "<tool_call>\n" + json.dumps({"name": name, "arguments": arguments}, ensure_ascii=False) + "\n</tool_call>"


def parse_tool_calls(text, tool_names):
    """Return (calls, error). calls is a list of {"name", "arguments"}; error explains a malformed call."""
    blocks = TOOL_CALL_RE.findall(text)
    if not blocks:
        stripped = text.strip()
        if stripped.startswith("{") and '"name"' in stripped:   # small models sometimes drop the tags
            blocks = [stripped]
        else:
            return [], None                                      # a normal answer, not a tool call
    calls = []
    for block in blocks:
        try:
            data = json.loads(block)
        except json.JSONDecodeError as err:
            return [], f"The tool call is not valid JSON ({err.msg}). Write it exactly as " \
                       '<tool_call>{"name": ..., "arguments": {...}}</tool_call>.'
        name, args = data.get("name"), data.get("arguments", {})
        if isinstance(args, str):
            try:
                args = json.loads(args) if args.strip() else {}
            except json.JSONDecodeError:
                return [], "The arguments must be a JSON object."
        if name not in tool_names:
            return [], f"Unknown tool '{name}'. Available tools: {', '.join(tool_names)}."
        if not isinstance(args, dict):
            return [], "The arguments must be a JSON object."
        calls.append({"name": name, "arguments": args})
    return calls, None


# ============================================================================ the agent loop
FAILED_ANSWER = "I could not complete that request."
RETRY_PREFIX = "Your last tool call could not be used"


async def run_agent_turn(session, model, tokenizer, tools, messages, max_steps=6, max_retries=1,
                         max_tool_calls=4, temperature=0.0, max_new_tokens=320, trace=print,
                         stop_event=None, generate_fn=None):
    """Run the think -> act -> observe loop for the last user message in `messages`.

    `messages` is updated in place, so a chat can continue. Returns (final_answer, charts, steps).
    Each tool step keeps the full tool result in "full_result"; the model only sees the shortened "result".
    generate_fn(messages) -> text can replace the model (used only to test the code without a model).
    """
    tool_names = [t["function"]["name"] for t in tools]
    charts, steps, retries, seen, n_calls = [], [], 0, set(), 0
    for _ in range(max_steps):
        if stop_event is not None and stop_event.is_set():
            return "(stopped)", charts, steps
        t0 = time.time()
        if generate_fn is not None:
            reply = generate_fn(messages)
        else:
            reply = generate_text(model, tokenizer, render_agent_prompt(tokenizer, messages, tools),
                                  max_new_tokens=max_new_tokens, temperature=temperature, stop_event=stop_event)
        if stop_event is not None and stop_event.is_set():
            return "(stopped)", charts, steps
        calls, error = parse_tool_calls(reply, tool_names)
        if not error and calls and n_calls + len(calls) > max_tool_calls:
            error = f"At most {max_tool_calls} tool calls per message. Answer with the results you have."
        if error:                                                 # self-correction: tell the model what was wrong
            trace(f"  [model] malformed tool call ({time.time() - t0:.0f}s): {error}")
            steps.append({"type": "malformed", "text": reply, "error": error})
            if retries >= max_retries:
                messages.append({"role": "assistant", "content": FAILED_ANSWER})
                return FAILED_ANSWER, charts, steps
            retries += 1
            messages.append({"role": "assistant", "content": reply})
            messages.append({"role": "user", "content": f"{RETRY_PREFIX}: {error} Try again, or answer directly."})
            continue
        if not calls:                                             # no tool call: this is the final answer
            reply = re.sub(r"</?tool_call>|</?tool_response>", "", reply).strip() or \
                ("Done." if charts else "Sorry, I could not answer that.")
            messages.append({"role": "assistant", "content": reply})
            steps.append({"type": "answer", "text": reply})
            trace(f"  [model] final answer ({time.time() - t0:.0f}s)")
            return reply, charts, steps
        messages.append({"role": "assistant", "content": reply})
        for call in calls:
            n_calls += 1
            key = json.dumps(call, sort_keys=True)
            trace(f"  [think] {call['name']}({json.dumps(call['arguments'], ensure_ascii=False)})  ({time.time() - t0:.0f}s)")
            if key in seen:                                       # loop guard: the same call twice
                full = json.dumps({"error": "You already made this exact call. Use its result or answer."})
            else:
                seen.add(key)
                full = tool_result_text(await session.call_tool(call["name"], call["arguments"]), limit=None)
            result = model_view(full)                              # what the model sees
            trace(f"  [observe] {full[:300]}{'...' if len(full) > 300 else ''}")
            try:
                parsed = json.loads(full)
                if isinstance(parsed, dict) and parsed.get("chart_path"):
                    charts.append(parsed["chart_path"])
            except json.JSONDecodeError:
                pass
            steps.append({"type": "tool", "name": call["name"], "arguments": call["arguments"],
                          "result": result, "full_result": full})
            messages.append({"role": "tool", "content": result})
    messages.append({"role": "assistant", "content": FAILED_ANSWER})
    return FAILED_ANSWER, charts, steps


# ============================================================================ MCP session
def server_parameters(server_script, knowledge_file, charts_dir, bootstrap="localhost:9092", offline_dir=None):
    from mcp import StdioServerParameters

    args = [str(server_script), "--knowledge", str(knowledge_file), "--charts-dir", str(charts_dir),
            "--bootstrap-servers", bootstrap]
    if offline_dir:
        args += ["--offline-dir", str(offline_dir)]
    return StdioServerParameters(command=sys.executable, args=args)


_SERVER_LOG = None


def server_errlog():
    """Where the MCP server's log messages (its stderr) go: mcp_server.log, so they do not mix with the chat.

    (Jupyter's stderr is not a real file, and on Windows the server cannot be started with it.)
    """
    global _SERVER_LOG
    if _SERVER_LOG is None:
        _SERVER_LOG = open(Path("mcp_server.log").resolve(), "a", encoding="utf-8")
    return _SERVER_LOG


def _run_in_new_loop(coroutine):
    # Jupyter on Windows switches asyncio to a loop type that cannot start subprocesses (such as the MCP
    # server), so on Windows we ask for the ProactorEventLoop, which can.
    loop = asyncio.ProactorEventLoop() if sys.platform == "win32" else asyncio.new_event_loop()
    try:
        return loop.run_until_complete(coroutine)
    finally:
        loop.run_until_complete(loop.shutdown_asyncgens())
        loop.close()


def run_sync(coroutine):
    """Run a coroutine to completion from ordinary code, including inside Jupyter (which has its own loop)."""
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(_run_in_new_loop, coroutine).result()


def trim_history(messages, max_user_turns=3):
    """Keep the system prompt and the last `max_user_turns` user requests (with their tool calls and results)."""
    system, rest = messages[:1], []
    for m in messages[1:]:                     # drop failed attempts: a bad tool call and the feedback on it
        if m["role"] == "user" and m["content"].startswith(RETRY_PREFIX):
            if rest and rest[-1]["role"] == "assistant":
                rest.pop()
            continue
        rest.append(m)
    starts = [i for i, m in enumerate(rest) if m["role"] == "user"]
    if len(starts) > max_user_turns:
        rest = rest[starts[-max_user_turns]:]
    return system + rest


class MCPConnection:
    """Starts the MCP server and keeps one session open for the whole chat."""

    def __init__(self, params):
        self.params = params
        self.stack = None
        self.session = None
        self.mcp_tools = []

    async def connect(self):
        from contextlib import AsyncExitStack
        from mcp import ClientSession
        from mcp.client.stdio import stdio_client

        self.stack = AsyncExitStack()
        read, write = await self.stack.enter_async_context(stdio_client(self.params, errlog=server_errlog()))
        self.session = await self.stack.enter_async_context(ClientSession(read, write))
        await self.session.initialize()
        self.mcp_tools = (await self.session.list_tools()).tools
        return self.session

    async def close(self):
        if self.stack is not None:
            try:
                await self.stack.aclose()
            except BaseException:                                  # the server may already be gone
                pass
            self.stack = None
