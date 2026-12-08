"""Model access behind one interface.

`BedrockClient` calls Amazon Bedrock Converse. `ScriptedClient` is a deterministic,
seeded simulation of a model: it knows the correct answer for each benchmark task
and returns it with configurable wrong-answer and error rates. Results produced
with `ScriptedClient` measure the orchestration code and the structure of each
planning strategy, not the ability of any real model.
"""

from __future__ import annotations

import json
import math
import os
import random
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

from .tasks import Task

DEFAULT_BEDROCK_MODEL_ID = "us.anthropic.claude-sonnet-4-6"

# Amazon Bedrock on-demand list prices, USD per 1M tokens (us-west-2).
MODEL_PRICING_USD_PER_1M: dict[str, dict[str, float]] = {
    "us.anthropic.claude-haiku-4-5-20251001-v1:0": {"input": 1.00, "output": 5.00},
    "us.anthropic.claude-sonnet-4-6": {"input": 3.00, "output": 15.00},
}
SCRIPTED_MODEL_NAME = "scripted model (deterministic simulation)"
SCRIPTED_PRICING = MODEL_PRICING_USD_PER_1M[DEFAULT_BEDROCK_MODEL_ID]


def price_for(model: str) -> dict[str, float]:
    return MODEL_PRICING_USD_PER_1M.get(model, SCRIPTED_PRICING)


def estimate_tokens(text: str) -> int:
    return max(1, math.ceil(len(text) / 4))


class LLMTransientError(Exception):
    """Throttling, timeout or another error worth retrying."""


@dataclass
class LLMResponse:
    text: str
    input_tokens: int
    output_tokens: int
    latency_ms: float
    model: str
    simulated: bool


class LLMClient(ABC):
    model: str
    simulated: bool

    @abstractmethod
    def complete(
        self, system: str, prompt: str, *, max_tokens: int = 1200, meta: dict[str, Any] | None = None
    ) -> LLMResponse:
        """Return the model's reply. `meta` is a side channel that only the scripted
        client reads; real clients ignore it."""


# --------------------------------------------------------------------------- Bedrock
_pace_lock = threading.Lock()
_last_call = 0.0


class BedrockClient(LLMClient):
    """Amazon Bedrock Runtime Converse. Credentials, profile and region come from the
    standard AWS environment (AWS_PROFILE, AWS_REGION); the model from BEDROCK_MODEL_ID."""

    simulated = False
    MAX_TRIES = 14
    RETRYABLE = {
        "ThrottlingException",
        "TooManyRequestsException",
        "ServiceUnavailableException",
        "ModelTimeoutException",
        "InternalServerException",
    }

    def __init__(
        self,
        model_id: str | None = None,
        region_name: str | None = None,
        min_interval_sec: float | None = None,
    ) -> None:
        import boto3
        from botocore.config import Config

        self.model = model_id or os.getenv("BEDROCK_MODEL_ID", DEFAULT_BEDROCK_MODEL_ID)
        self.region_name = region_name or os.getenv("AWS_REGION", "us-west-2")
        self.min_interval_sec = (
            float(min_interval_sec)
            if min_interval_sec is not None
            else float(os.getenv("BEDROCK_MIN_INTERVAL_SEC", "0.2"))
        )
        self._client = boto3.client(
            "bedrock-runtime",
            region_name=self.region_name,
            config=Config(
                retries={"max_attempts": 1, "mode": "standard"}, read_timeout=60, connect_timeout=15
            ),
        )

    def _pace(self) -> None:
        global _last_call
        with _pace_lock:
            wait = self.min_interval_sec - (time.monotonic() - _last_call)
            if wait > 0:
                time.sleep(wait)
            _last_call = time.monotonic()

    def complete(
        self, system: str, prompt: str, *, max_tokens: int = 1200, meta: dict[str, Any] | None = None
    ) -> LLMResponse:
        from botocore.exceptions import BotoCoreError, ClientError

        delay = 1.0
        last = self.MAX_TRIES - 1
        for attempt in range(self.MAX_TRIES):
            self._pace()
            t0 = time.perf_counter()
            try:
                resp = self._client.converse(
                    modelId=self.model,
                    system=[{"text": system}],
                    messages=[{"role": "user", "content": [{"text": prompt}]}],
                    inferenceConfig={"maxTokens": max_tokens, "temperature": 0.0},
                )
            except ClientError as exc:
                code = exc.response.get("Error", {}).get("Code", "")
                if code in self.RETRYABLE and attempt < last:
                    # Throttling is an account quota matter, not model behaviour: wait it out here
                    # so it does not show up as extra model calls in the strategy metrics.
                    time.sleep(delay * (0.5 + random.random()))
                    delay = min(delay * 2, 20.0)
                    continue
                if code in self.RETRYABLE:
                    raise LLMTransientError(code) from exc
                raise
            except BotoCoreError as exc:
                raise LLMTransientError(str(exc)) from exc
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            blocks = resp["output"]["message"]["content"]
            text = "\n".join(b["text"] for b in blocks if "text" in b).strip()
            usage = resp.get("usage", {})
            return LLMResponse(
                text=text,
                input_tokens=int(usage.get("inputTokens", 0)),
                output_tokens=int(usage.get("outputTokens", 0)),
                latency_ms=latency_ms,
                model=self.model,
                simulated=False,
            )
        raise LLMTransientError("retries exhausted")


# -------------------------------------------------------------------------- scripted
def step_signature(step: dict[str, Any]) -> str:
    """Canonical form of a tool call; dependency order does not matter."""
    return json.dumps(
        {"tool": step.get("tool"), "args": step.get("args") or {}, "deps": sorted(step.get("deps") or [])},
        sort_keys=True,
    )


class ScriptedClient(LLMClient):
    """Deterministic stand-in for a model.

    For each call it looks up the correct tool call(s) from the task definition, then
    applies seeded noise:

    * `wrong_rate`: probability that any single tool-call decision is wrong. Half of
      the wrong decisions are loud (the tool rejects them), half are silent (the tool
      runs and produces a wrong value). The same rate applies to every strategy.
    * `error_rate`: probability that a call fails outright, half as a transient
      error, half as truncated JSON.
    * `critic_detect_rate` / `critic_false_positive_rate`: how often a critique call
      flags a wrong step, and how often it flags a correct one.

    It does not read the prompt. Prompts are still built in full, and token counts
    are estimated from their real length at 4 characters per token.
    """

    simulated = True
    model = SCRIPTED_MODEL_NAME

    def __init__(
        self,
        tasks: dict[str, Task],
        kv_keys: list[str],
        *,
        seed: int = 0,
        wrong_rate: float = 0.06,
        error_rate: float = 0.03,
        critic_detect_rate: float = 0.75,
        critic_false_positive_rate: float = 0.02,
    ) -> None:
        self.tasks = tasks
        self.kv_keys = sorted(kv_keys)
        self.seed = seed
        self.wrong_rate = wrong_rate
        self.error_rate = error_rate
        self.critic_detect_rate = critic_detect_rate
        self.critic_false_positive_rate = critic_false_positive_rate
        self._counters: dict[str, int] = {}

    def params(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "wrong_rate": self.wrong_rate,
            "error_rate": self.error_rate,
            "critic_detect_rate": self.critic_detect_rate,
            "critic_false_positive_rate": self.critic_false_positive_rate,
            "token_estimate": "ceil(characters / 4)",
            "latency_model_ms": "300 + 0.02 * input_tokens + 12 * output_tokens",
        }

    # -- oracle and noise
    @staticmethod
    def _truth(task: Task, node_id: str) -> dict[str, Any]:
        for n in task.nodes:
            if n.id == node_id:
                return {"node": n.id, "tool": n.tool, "args": dict(n.args), "deps": list(n.deps)}
        raise KeyError(node_id)

    def _corrupt(self, rng: random.Random, step: dict[str, Any]) -> dict[str, Any]:
        s = {
            "node": step["node"],
            "tool": step["tool"],
            "args": dict(step["args"]),
            "deps": list(step["deps"]),
        }
        loud = rng.random() < 0.5
        if s["tool"] == "lookup":
            if loud:
                s["args"]["key"] = "K99"
            else:
                s["args"]["key"] = rng.choice([k for k in self.kv_keys if k != s["args"]["key"]])
        elif s["tool"] == "compute":
            if loud:
                s["args"] = {"op": "avg"}
            elif s["args"]["op"] == "scale":
                s["args"]["k"] = s["args"]["k"] + 1
            else:
                s["args"]["op"] = rng.choice(
                    [o for o in ("sum", "max", "min", "prod_mod") if o != s["args"]["op"]]
                )
        else:
            if loud:
                s["deps"] = []
            else:
                s["args"]["record_id"] = s["args"]["record_id"] + "-x"
        return s

    def _decide(self, rng: random.Random, task: Task, node_id: str) -> dict[str, Any]:
        truth = self._truth(task, node_id)
        return self._corrupt(rng, truth) if rng.random() < self.wrong_rate else truth

    # -- modes
    def _answer(self, rng: random.Random, task: Task, meta: dict[str, Any]) -> dict[str, Any]:
        mode = meta["mode"]
        ids = [n.id for n in task.nodes]
        if mode == "react":
            done = set(meta.get("done", []))
            todo = [i for i in ids if i not in done]
            if not todo:
                return {"thought": "Every step has a result. The task is complete.", "final": True}
            step = self._decide(rng, task, todo[0])
            return {
                "thought": f"{todo[0]} is the next step whose inputs are available, so run it now.",
                "action": step,
            }
        if mode == "plan" and "fix_nodes" in meta:
            # Re-plan after a tool error: keep the earlier plan, redo the failed step.
            meta = {**meta, "issues": meta["fix_nodes"], "plan": meta.get("prev_plan", [])}
            mode = "revise"
        if mode == "plan":
            return {"plan": [self._decide(rng, task, i) for i in ids]}
        if mode == "critique":
            issues = []
            for step in meta.get("plan", []):
                nid = step.get("node")
                if nid not in ids:
                    issues.append({"node": nid, "problem": "step is not part of the task"})
                    continue
                wrong = step_signature(step) != step_signature(self._truth(task, nid))
                p = self.critic_detect_rate if wrong else self.critic_false_positive_rate
                if rng.random() < p:
                    issues.append({"node": nid, "problem": "tool call does not match the task statement"})
            planned = {s.get("node") for s in meta.get("plan", [])}
            for nid in ids:
                if nid not in planned:
                    issues.append({"node": nid, "problem": "step is missing from the plan"})
            return {"issues": issues}
        if mode == "revise":
            flagged = set(meta.get("issues", []))
            by_node = {s.get("node"): s for s in meta.get("plan", [])}
            out = []
            for nid in ids:
                if nid in flagged or nid not in by_node:
                    out.append(self._decide(rng, task, nid))
                else:
                    out.append(by_node[nid])
            return {"plan": out}
        if mode in ("specialist", "tiebreak"):
            return self._decide(rng, task, meta["node"])
        raise ValueError(f"unknown mode {mode!r}")

    def complete(
        self, system: str, prompt: str, *, max_tokens: int = 1200, meta: dict[str, Any] | None = None
    ) -> LLMResponse:
        if not meta or "task_id" not in meta:
            raise ValueError("ScriptedClient needs meta with task_id and mode")
        stream = f"{meta['task_id']}|{meta.get('strategy', '')}"
        idx = self._counters.get(stream, 0)
        self._counters[stream] = idx + 1
        rng = random.Random(f"{self.seed}|{stream}|{idx}")
        in_tok = estimate_tokens(system) + estimate_tokens(prompt)
        fail = rng.random()
        if fail < self.error_rate / 2:
            raise LLMTransientError("simulated throttling")
        text = json.dumps(self._answer(rng, self.tasks[meta["task_id"]], meta))
        if fail < self.error_rate:
            text = text[: max(1, int(len(text) * 0.6))]
        out_tok = estimate_tokens(text)
        latency = round(300 + 0.02 * in_tok + 12 * out_tok, 2)
        return LLMResponse(text, in_tok, out_tok, latency, self.model, True)
