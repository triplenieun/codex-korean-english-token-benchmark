"""Local subscription-authenticated Codex App Server transport."""

import json
import os
from pathlib import Path
from queue import Empty, Queue
import subprocess
from tempfile import TemporaryDirectory
from threading import Thread
from time import monotonic
import tomllib


USAGE_FIELDS = ("inputTokens", "cachedInputTokens", "outputTokens", "reasoningOutputTokens")
TOOL_ITEMS = {
    "commandExecution", "fileChange", "mcpToolCall", "dynamicToolCall", "collabAgentToolCall",
    "webSearch", "imageView", "imageGeneration", "browserUse", "computerUse", "functionCallOutput",
}


class ExperimentError(RuntimeError):
    pass


class ConnectionLost(ExperimentError):
    pass


class LimitReached(ExperimentError):
    pass


def isolation_settings(environment):
    config_path = Path(environment.get("CODEX_HOME") or Path.home() / ".codex") / "config.toml"
    settings = {"features.hooks": False, "skills.max_context_tokens": 1,
                "apps._default.enabled": False}
    if config_path.is_file():
        with config_path.open("rb") as stream:
            config = tomllib.load(stream)
        for name in config.get("mcp_servers", {}):
            # An MCP entry must specify a transport even when disabled.
            settings[f"mcp_servers.{json.dumps(name)}"] = {'command': 'codex', 'enabled': False}
        for name in config.get("plugins", {}):
            settings[f"plugins.{json.dumps(name)}.enabled"] = False
    return settings


def server_error(error):
    if isinstance(error, dict):
        info = error.get("codexErrorInfo") or (error.get("data") or {})
        message = str(error.get("message", "Codex request failed"))
        detail = json.dumps(info, ensure_ascii=False).lower()
    else:
        message = str(error or "Codex request failed")
        detail = ""
    signal = f"{message.lower()} {detail}"
    if any(value in signal for value in (
        "usage limit", "usage_limit", "usagelimitexceeded", "rate_limit_reached", "credits depleted",
        "rate limit", "insufficient_quota",
    )):
        return LimitReached(message)
    if any(value in signal for value in (
        "connection", "disconnect", "timeout", "timed out", "overloaded", "streamdisconnected",
    )):
        return ConnectionLost(message)
    return ExperimentError(message)


def turn_usage(before, after):
    if not isinstance(after, dict) or any(type(after.get(key)) is not int for key in USAGE_FIELDS):
        raise ExperimentError("The turn did not report all required token counters.")
    result = {key: after[key] - before.get(key, 0) for key in USAGE_FIELDS}
    if min(result.values()) < 0 or not (
        result["cachedInputTokens"] <= result["inputTokens"]
        and result["reasoningOutputTokens"] <= result["outputTokens"]
        and result["inputTokens"] > 0
    ):
        raise ExperimentError(f"Invalid per-turn token counters: {result}")
    return result


class CodexServer:
    def __init__(self, executable, stderr_path, turn_timeout):
        self.executable = executable
        self.stderr_path = stderr_path
        self.turn_timeout = turn_timeout
        self.messages = Queue()
        self.request_id = 0
        self.totals = {}
        self.limit = None

    def __enter__(self):
        self.temp = TemporaryDirectory(prefix="codex-token-experiment-")
        self.process = None
        try:
            directory = Path(self.temp.name)
            environment = os.environ.copy()
            for key in ("OPENAI_API_KEY", "CODEX_API_KEY", "OPENAI_BASE_URL", "CODEX_ACCESS_TOKEN"):
                environment.pop(key, None)
            command = [self.executable, "app-server", "--listen", "stdio://"]
            settings = {
                "sqlite_home": directory.as_posix(), "log_dir": directory.as_posix(),
                "model_provider": "openai", "web_search": "disabled",
                **isolation_settings(environment),
            }
            for key, value in settings.items():
                if isinstance(value, dict):
                    value = "{ " + ", ".join(f"{field} = {json.dumps(item)}" for field, item in value.items()) + " }"
                else:
                    value = json.dumps(value)
                command.extend(["-c", f"{key}={value}"])
            with self.stderr_path.open("ab") as stderr:
                self.process = subprocess.Popen(
                    command, cwd=directory, env=environment, stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE, stderr=stderr,
                )
            Thread(target=self.read_stdout, daemon=True).start()
            self.request("initialize", {"clientInfo": {"name": "token_experiment", "version": "1.0.0"}})
            self.send({"method": "initialized"})
            account = self.request("account/read").get("account") or {}
            if account.get("type") != "chatgpt":
                raise ExperimentError("A local ChatGPT subscription login is required.")
            return self
        except BaseException:
            self.__exit__(None, None, None)
            raise

    def __exit__(self, *_):
        if self.process is not None:
            if self.process.poll() is None:
                try:
                    self.process.stdin.close()
                    self.process.wait(timeout=3)
                except (OSError, subprocess.TimeoutExpired):
                    self.process.kill()
                    self.process.wait()
            self.process.stdout.close()
            if not self.process.stdin.closed:
                self.process.stdin.close()
        try:
            self.temp.cleanup()
        except OSError:
            pass

    def read_stdout(self):
        try:
            for line in self.process.stdout:
                self.messages.put(json.loads(line))
        except (OSError, ValueError) as error:
            self.messages.put(ConnectionLost(f"Invalid App Server stream: {error}"))
        finally:
            self.messages.put(ConnectionLost(f"App Server closed stdout. See {self.stderr_path}."))

    def send(self, message):
        try:
            self.process.stdin.write((json.dumps(message, ensure_ascii=False) + "\n").encode("utf-8"))
            self.process.stdin.flush()
        except OSError as error:
            raise ConnectionLost(f"App Server stdin failed: {error}") from error

    def receive(self, deadline):
        try:
            message = self.messages.get(timeout=max(0, deadline - monotonic()))
        except Empty as error:
            raise ConnectionLost(f"Timed out waiting for App Server. See {self.stderr_path}.") from error
        if isinstance(message, Exception):
            raise message
        if "method" in message and "id" in message:
            self.send({"id": message["id"], "error": {
                "code": -32601, "message": "This experiment does not grant tools or interactive input.",
            }})
        if message.get("method") == "account/rateLimits/updated":
            snapshot = message["params"].get("rateLimits")
            if snapshot and (snapshot.get("limitId") or "codex") == "codex":
                self.record_limits(snapshot)
        return message

    def request(self, method, params=None, events=None):
        self.request_id += 1
        request_id = self.request_id
        self.send({"id": request_id, "method": method, "params": params or {}})
        deadline = monotonic() + 40
        while True:
            message = self.receive(deadline)
            if message.get("id") == request_id and "method" not in message:
                if "error" in message:
                    raise server_error(message["error"])
                return message["result"]
            if events is not None:
                events.append(message)

    def record_limits(self, snapshot):
        if snapshot.get("rateLimitReachedType") or snapshot.get("spendControlReached"):
            self.limit = "Codex reported a usage or spend limit."
        for window in (snapshot.get("primary"), snapshot.get("secondary")):
            if window and window.get("usedPercent", 0) >= 100:
                self.limit = "The included Codex usage window is exhausted."

    def check_limits(self, refresh=False):
        if refresh:
            limits = self.request("account/rateLimits/read")
            if limits.get("ordinaryUsageAllowed") is False:
                self.limit = "The account does not currently allow ordinary Codex usage."
            self.record_limits((limits.get("rateLimitsByLimitId") or {}).get("codex")
                               or limits.get("rateLimits") or {})
        if self.limit:
            raise LimitReached(self.limit)

    def new_session(self, model):
        result = self.request("thread/start", {
            "model": model, "modelProvider": "openai", "serviceTier": "default", "ephemeral": True,
            "approvalPolicy": "never", "sandbox": "read-only",
        })
        thread = result["thread"]
        if (not thread.get("ephemeral") or thread.get("modelProvider") != "openai"
                or result.get("model") != model):
            raise ExperimentError("Expected an ephemeral session on the OpenAI provider.")
        self.totals[thread["id"]] = {}
        return thread["id"]

    def release_session(self, session_id):
        try:
            self.request("thread/unsubscribe", {"threadId": session_id})
        finally:
            self.totals.pop(session_id, None)

    def run_turn(self, session_id, model, effort, prompt):
        self.check_limits()
        start = monotonic()
        early_events = []
        result = self.request("turn/start", {
            "threadId": session_id, "model": model, "effort": effort, "serviceTierForTurn": "default",
            "input": [{"type": "text", "text": prompt, "text_elements": []}],
        }, events=early_events)
        turn_id = result["turn"]["id"]
        deadline = start + self.turn_timeout
        events = iter(early_events)
        answer = None
        total = None
        reroutes = []
        tools = set()
        while True:
            message = next(events, None)
            if message is None:
                message = self.receive(deadline)
            method = message.get("method")
            data = message.get("params") or {}
            if data.get("threadId") != session_id:
                continue
            turn = data.get("turn") or {}
            if (data.get("turnId") or turn.get("id")) != turn_id:
                continue
            if method == "thread/tokenUsage/updated":
                total = data["tokenUsage"]["total"]
            elif method == "model/rerouted":
                reroutes.append({"from_model": data.get("fromModel"), "to_model": data.get("toModel")})
            elif method in {"item/started", "item/completed"}:
                item = data["item"]
                kind = item["type"]
                if kind in TOOL_ITEMS:
                    tools.add(kind)
                if method == "item/completed" and kind == "agentMessage" and item.get("phase") != "commentary":
                    answer = item.get("text")
            elif method == "turn/completed":
                if turn["status"] != "completed":
                    raise server_error(turn.get("error"))
                if not answer or not answer.strip():
                    raise ExperimentError(f"{turn_id} completed without an answer.")
                usage = turn_usage(self.totals[session_id], total)
                self.totals[session_id] = total
                return {"turn_id": turn_id, "response": answer, "usage": usage,
                        "seconds": monotonic() - start, "reroutes": reroutes, "tools": sorted(tools)}
