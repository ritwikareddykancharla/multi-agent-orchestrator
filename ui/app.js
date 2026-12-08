/* Static UI. Reads data/results.json, data/results_bedrock.json and data/trace_*.json. */
(() => {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  const num = (v, d = 0) => (v === null || v === undefined ? "n/a" : Number(v).toLocaleString("en-US", { minimumFractionDigits: d, maximumFractionDigits: d }));
  const pct = (v) => (v === null || v === undefined ? "n/a" : (v * 100).toFixed(1) + "%");
  const getJSON = (path) => fetch(path).then((r) => (r.ok ? r.json() : Promise.reject(new Error(path + " " + r.status))));

  // ---------------------------------------------------------------- theme
  const themeBtn = $("theme");
  const setTheme = (t) => {
    document.documentElement.dataset.theme = t;
    themeBtn.textContent = t === "dark" ? "Light theme" : "Dark theme";
    try { localStorage.setItem("theme", t); } catch (e) { /* storage unavailable */ }
  };
  let saved = null;
  try { saved = localStorage.getItem("theme"); } catch (e) { /* storage unavailable */ }
  setTheme(saved || (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light"));
  themeBtn.addEventListener("click", () => setTheme(document.documentElement.dataset.theme === "dark" ? "light" : "dark"));

  // --------------------------------------------------------------- replay
  const SCENARIO_LABEL = {
    kill: "Agent killed mid-node", hang: "Tool hangs past timeout", malformed: "Malformed tool output",
    coordinator_crash: "Coordinator restart", cycle: "Dependency cycle",
  };
  const SYSTEM_LABEL = { orchestrator: "orchestrator", baseline: "baseline" };
  const NODE_W = 92, NODE_H = 52, COL = 132, ROW = 66;
  let trace = null, view = null, t = 0, playing = null;

  function prepare(tr) {
    const ev = tr.events.map((e, i) => ({ ...e, i })).sort((a, b) => a.t_ms - b.t_ms || a.i - b.i);
    const resumedAt = ev.findIndex((e) => e.type === "workflow_resumed");
    if (resumedAt > 0) {
      ev.splice(resumedAt, 0, { t_ms: ev[resumedAt - 1].t_ms, type: "coordinator_stopped" });
    }
    const end = ev.length ? ev[ev.length - 1].t_ms : 1;

    // layout: longest-path layers, ignoring the injected cycle edge
    const skip = tr.scenario === "cycle" && tr.fault ? tr.fault.node_id + "<" + tr.fault.add_dep : null;
    const deps = {};
    tr.nodes.forEach((n) => { deps[n.id] = n.deps.filter((d) => n.id + "<" + d !== skip); });
    const level = {};
    const lv = (id) => (id in level ? level[id] : (level[id] = deps[id].length ? 1 + Math.max(...deps[id].map(lv)) : 0));
    tr.nodes.forEach((n) => lv(n.id));
    const cols = [];
    tr.nodes.forEach((n) => { (cols[level[n.id]] = cols[level[n.id]] || []).push(n.id); });
    const maxRows = Math.max(...cols.map((c) => c.length));
    const pos = {};
    cols.forEach((c, x) => c.forEach((id, y) => {
      pos[id] = { x: 16 + x * COL, y: 12 + (y + (maxRows - c.length) / 2) * ROW };
    }));
    const size = { w: 32 + (cols.length - 1) * COL + NODE_W, h: 24 + (maxRows - 1) * ROW + NODE_H };

    // agent lanes
    const agents = [], segs = [], deaths = [], open = {};
    const lane = (a) => { if (!agents.includes(a)) agents.push(a); };
    const close = (agent, at, cls) => { const s = open[agent]; if (s) { s.end = at; s.cls = cls; delete open[agent]; } };
    ev.forEach((e) => {
      if (e.type === "node_assigned") {
        lane(e.agent);
        close(e.agent, e.t_ms, "lost");
        const s = { agent: e.agent, node: e.node, attempt: e.attempt, start: e.t_ms, end: null, cls: "ok" };
        open[e.agent] = s; segs.push(s);
      } else if (e.type === "node_completed") {
        const s = open[e.agent];
        if (s && s.node === e.node) close(e.agent, e.t_ms, s.attempt > 1 ? "retry" : "ok");
      } else if (e.type === "node_failed" || e.type === "node_timeout") {
        Object.values(open).filter((s) => s.node === e.node).forEach((s) => close(s.agent, e.t_ms, "lost"));
      } else if (e.type === "agent_died") {
        close(e.agent, e.t_ms, "lost");
        if (agents.includes(e.agent)) deaths.push({ agent: e.agent, t: e.t_ms });
      } else if (e.type === "coordinator_stopped") {
        Object.keys(open).forEach((a) => close(a, e.t_ms, "lost"));
      } else if (e.type === "agent_ready" && /\.r\d+$/.test(e.agent)) {
        lane(e.agent);
      }
    });
    Object.keys(open).forEach((a) => close(a, end, "lost"));
    return { ev, end: Math.max(end, 1), pos, size, agents, segs, deaths, skip };
  }

  function stateAt(time) {
    const st = {};
    trace.nodes.forEach((n) => { st[n.id] = { s: "pending" }; });
    const seen = [];
    for (const e of view.ev) {
      if (e.t_ms > time) break;
      seen.push(e);
      const n = e.node && st[e.node];
      switch (e.type) {
        case "node_assigned": Object.assign(n, { s: e.attempt > 1 ? "reassigned" : "running", agent: e.agent, attempt: e.attempt }); break;
        case "node_completed": Object.assign(n, { s: "completed", agent: e.agent, attempt: e.attempt }); break;
        case "node_failed": case "node_timeout": n.s = "failed"; break;
        case "retry_scheduled": n.s = "backoff"; break;
        case "node_skipped": n.s = "cancelled"; break;
        case "workflow_restarted": Object.values(st).forEach((x) => { x.s = "pending"; x.agent = null; }); break;
        case "coordinator_stopped": Object.values(st).forEach((x) => { if (x.s !== "completed") { x.s = "pending"; x.agent = null; } }); break;
        case "workflow_rejected": case "deadlock_detected": Object.values(st).forEach((x) => { if (x.s !== "completed") x.s = "cancelled"; }); break;
        case "workflow_finished":
          if (e.status !== "COMPLETED") Object.values(st).forEach((x) => { if (x.s !== "completed" && x.s !== "failed") x.s = "cancelled"; });
          break;
        default: break;
      }
    }
    return { st, seen };
  }

  function toolLabel(n) {
    if (n.tool === "lookup") return "lookup " + n.args.key;
    if (n.tool === "write_record") return "write record";
    return n.args.op === "scale" ? "scale ×" + n.args.k : n.args.op;
  }

  function drawDag(st) {
    const { pos, size, skip } = view;
    let h = "";
    trace.nodes.forEach((n) => n.deps.forEach((d) => {
      const a = pos[d], b = pos[n.id];
      const isCycle = n.id + "<" + d === skip;
      const x1 = a.x + (isCycle ? 0 : NODE_W), y1 = a.y + NODE_H / 2, x2 = b.x + (isCycle ? NODE_W : 0), y2 = b.y + NODE_H / 2;
      const path = isCycle
        ? `M${x1} ${y1 - 14}C${x1 - 30} ${y1 - 60},${x2 + 30} ${y2 - 60},${x2} ${y2 - 14}`
        : `M${x1} ${y1}C${x1 + 26} ${y1},${x2 - 26} ${y2},${x2} ${y2}`;
      h += `<path class="edge${isCycle ? " cycle" : st[d].s === "completed" ? " live" : ""}" d="${path}"/>`;
    }));
    trace.nodes.forEach((n) => {
      const p = pos[n.id], s = st[n.id];
      const third = s.s === "running" || s.s === "reassigned" ? s.agent
        : s.s === "backoff" ? "waiting to retry" : s.s === "failed" ? "attempt failed" : s.s === "cancelled" ? "not run" : toolLabel(n);
      const badge = s.attempt > 1 ? `<text class="badge" x="${p.x + NODE_W - 6}" y="${p.y + 13}" style="text-anchor:end">try ${s.attempt}</text>` : "";
      h += `<g class="node ${s.s}"><title>${esc(n.id)}: ${esc(toolLabel(n))}, ${esc(s.s)}</title>` +
        `<rect x="${p.x}" y="${p.y}" width="${NODE_W}" height="${NODE_H}" rx="6"/>` +
        `<text class="nid" x="${p.x + NODE_W / 2}" y="${p.y + 22}">${esc(n.id)}</text>` +
        `<text class="${third === toolLabel(n) ? "ntool" : "nagent"}" x="${p.x + NODE_W / 2}" y="${p.y + 40}">${esc(third)}</text>${badge}</g>`;
    });
    const svg = $("dag");
    svg.setAttribute("viewBox", `0 0 ${Math.max(size.w, 560)} ${size.h + (skip ? 30 : 0)}`);
    svg.innerHTML = skip ? `<g transform="translate(0,30)">${h}</g>` : h;
  }

  function drawLanes(time) {
    const { agents, segs, deaths, end } = view;
    const L = 104, W = 760, R = 22, top = 18;
    const x = (ms) => L + (ms / end) * (W - L - 10);
    let h = "";
    const ticks = 5;
    for (let i = 0; i <= ticks; i++) {
      const ms = (end * i) / ticks;
      h += `<text class="axis" x="${x(ms)}" y="11" text-anchor="${i === 0 ? "start" : i === ticks ? "end" : "middle"}">${num(ms)} ms</text>`;
    }
    agents.forEach((a, i) => {
      const y = top + i * R;
      const death = deaths.find((d) => d.agent === a);
      const dead = death && death.t <= time;
      h += `<line class="lane-line" x1="${L}" x2="${W - 10}" y1="${y + R - 3}" y2="${y + R - 3}"/>`;
      if (dead) h += `<rect class="down" x="${x(death.t)}" y="${y + 1}" width="${x(time) - x(death.t)}" height="${R - 6}"/>`;
      h += `<text class="lane-label${dead ? " dead" : ""}" x="0" y="${y + 13}">${esc(a)}</text>`;
      if (death) {
        const dx = x(death.t), o = death.t <= time ? 1 : 0.25;
        h += `<g opacity="${o}"><line class="kill-mark" x1="${dx - 5}" y1="${y + 2}" x2="${dx + 5}" y2="${y + R - 6}"/><line class="kill-mark" x1="${dx + 5}" y1="${y + 2}" x2="${dx - 5}" y2="${y + R - 6}"/></g>`;
      }
    });
    segs.forEach((s) => {
      const y = top + agents.indexOf(s.agent) * R + 1;
      const future = s.start > time;
      const w = Math.max(2, x(s.end) - x(s.start));
      const cls = !future && s.end > time ? "ok" : s.cls;
      h += `<rect class="seg ${cls}${future ? " future" : ""}" x="${x(s.start)}" y="${y}" width="${w}" height="${R - 6}" rx="2"><title>${esc(s.node)} on ${esc(s.agent)}, attempt ${s.attempt}</title></rect>`;
      if (w > 20) h += `<text class="seg-text${future ? " future" : ""}" x="${x(s.start) + w / 2}" y="${y + 12}">${esc(s.node)}</text>`;
    });
    const H = top + agents.length * R + 4;
    h += `<line class="playhead" x1="${x(time)}" x2="${x(time)}" y1="14" y2="${H}"/>`;
    const svg = $("lanes");
    svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
    svg.innerHTML = h;
  }

  function describe(e) {
    switch (e.type) {
      case "workflow_started": return ["", `Workflow submitted: ${e.nodes} nodes`];
      case "checkpoint_written": return ["k-ck", `Checkpoint ${e.seq} written${e.node ? " after " + e.node : ""}`];
      case "node_assigned": return e.attempt > 1
        ? ["k-re", `${e.node} ${e.reassigned_from ? "reassigned" : "sent again"} to ${e.agent}, attempt ${e.attempt}`]
        : ["", `${e.node} assigned to ${e.agent}`];
      case "node_completed": return ["k-ok", `${e.node} completed by ${e.agent}, value ${e.value}`];
      case "fault_injected":
        if (e.kind === "kill") return ["k-fail", `Fault: SIGKILL to ${e.agent} (pid ${e.pid}) inside ${e.node}, ${e.point === "after_tool" ? "after its write was committed" : "before its tool call"}`];
        if (e.kind === "hang") return ["k-fail", `Fault: the tool call in ${e.node} stops responding`];
        return ["k-fail", `Fault: the tool in ${e.node} returns truncated JSON`];
      case "agent_died": return ["k-fail", e.reason === "timeout" ? `${e.agent} killed by the coordinator` : `${e.agent} process exited`];
      case "agent_ready": return /\.r\d+$/.test(e.agent) ? ["", `Replacement process ${e.agent} is ready`] : null;
      case "node_failed": return ["k-fail", `${e.node} attempt ${e.attempt} failed: ${String(e.kind).replace(/_/g, " ")}`];
      case "retry_scheduled": return ["", `${e.node} will be retried${e.backoff_ms ? " after " + num(e.backoff_ms, 1) + " ms backoff" : " immediately"}`];
      case "node_timeout": return ["k-fail", `${e.node} got no result from ${e.agent} before the timeout`];
      case "node_recovered": return ["k-ok", `${e.node} recovered ${num(e.recovery_ms, 1)} ms after the fault`];
      case "workflow_restarted": return ["k-fail", `Restart from the first node: ${e.discarded_nodes} finished results discarded`];
      case "coordinator_stopped": return ["k-fail", "Coordinator stopped; everything it held in memory is gone"];
      case "workflow_resumed": return ["k-re", `New coordinator resumed from checkpoint ${e.from_checkpoint}: ${e.completed.length} nodes already complete`];
      case "workflow_rejected": return ["k-fail", `Rejected before any node ran: ${e.reason}`];
      case "stalled": return ["k-fail", `Stalled, no runnable node left. Blocked: ${e.blocked.join(", ")}`];
      case "deadlock_detected": return ["k-fail", `Deadlock detected: ${(e.cycle || e.blocked).join(" → ")}`];
      case "workflow_finished": return [e.status === "COMPLETED" ? "k-ok" : "k-fail", `Workflow ${e.status.toLowerCase()}`];
      default: return null;
    }
  }

  function drawLog(seen) {
    const rows = seen.map((e) => [e, describe(e)]).filter((r) => r[1]);
    const ol = $("log");
    ol.innerHTML = rows.length
      ? rows.map(([e, d]) => `<li class="${d[0]}"><time>${num(e.t_ms, 1)}</time><span>${esc(d[1])}</span></li>`).join("")
      : '<li class="empty">Nothing has happened yet. Press play or drag the slider.</li>';
    ol.scrollTop = ol.scrollHeight;
  }

  function render() {
    const { st, seen } = stateAt(t);
    drawDag(st);
    drawLanes(t);
    drawLog(seen);
    $("clock").textContent = num(t, 1) + " ms";
    $("time").value = Math.round((t / view.end) * 1000);
  }

  function stop() { if (playing) cancelAnimationFrame(playing); playing = null; $("play").textContent = "Play"; }
  function play() {
    if (playing) { stop(); return; }
    if (t >= view.end) t = 0;
    $("play").textContent = "Pause";
    const speed = view.end / 14000;
    let last = performance.now();
    const step = (now) => {
      t = Math.min(view.end, t + (now - last) * speed);
      last = now;
      render();
      if (t >= view.end) { stop(); return; }
      playing = requestAnimationFrame(step);
    };
    playing = requestAnimationFrame(step);
  }

  function showTrace(tr) {
    stop();
    trace = tr; view = prepare(tr); t = 0;
    const s = tr.summary;
    const cell = (label, value, cls) => `<span class="${cls || ""}">${label} <b>${value}</b></span>`;
    $("trace-summary").innerHTML = [
      cell("Task", esc(tr.task_id)),
      cell("Result", esc(s.status.toLowerCase()), s.status === "COMPLETED" ? "good" : "bad"),
      cell("Node runs", s.executions + " for " + tr.nodes.length + " nodes"),
      cell("Completed nodes run again", s.completed_nodes_rerun, s.completed_nodes_rerun ? "bad" : "good"),
      cell("Duplicate writes", s.duplicate_side_effects, s.duplicate_side_effects ? "bad" : "good"),
      s.recovery_ms !== null ? cell("Recovery", num(s.recovery_ms, 1) + " ms") : "",
      cell("Agents", esc(tr.config.agents)),
      cell("Mock tool latency", tr.config.tool_latency_ms + " ms"),
    ].join("");
    const marks = [];
    const first = (type, label, pred) => { const e = view.ev.find((x) => x.type === type && (!pred || pred(x))); if (e) marks.push([label, e.t_ms]); };
    first("fault_injected", "Fault");
    first("agent_died", "Agent down");
    first("node_timeout", "Timeout");
    first("workflow_restarted", "Restart");
    first("coordinator_stopped", "Coordinator stops");
    first("workflow_resumed", "Resume");
    first("node_assigned", "Reassignment", (x) => x.attempt > 1);
    first("node_recovered", "Recovered");
    first("workflow_rejected", "Rejected");
    first("stalled", "Stalled");
    marks.push(["End", view.end]);
    t = Math.min(view.end, marks[0][1] + 0.01);  // open on the first interesting moment
    $("jumps").innerHTML = '<span class="jl">Jump to</span>' + marks.map(([l, at]) => `<button type="button" data-t="${at}">${l}</button>`).join("");
    render();
  }

  $("jumps").addEventListener("click", (e) => {
    const b = e.target.closest("button[data-t]");
    if (!b) return;
    stop(); t = Math.min(view.end, Number(b.dataset.t) + 0.01); render();
  });
  $("time").addEventListener("input", (e) => { stop(); t = (Number(e.target.value) / 1000) * view.end; render(); });
  $("play").addEventListener("click", play);

  function legend() {
    const items = [["Pending", "--idle", "--surface"], ["Running", "--run", "--run-soft"], ["Completed", "--ok", "--ok-soft"],
      ["Failed attempt", "--fail", "--fail-soft"], ["Reassigned run", "--re", "--re-soft"]];
    $("legend").innerHTML = items.map(([l, c, f]) => `<span style="--c:var(${c});--f:var(${f})">${l}</span>`).join("");
  }

  async function initTraces(index) {
    const tabs = $("trace-tabs");
    const cache = {};
    const select = async (item, btn) => {
      tabs.querySelectorAll("button").forEach((b) => b.setAttribute("aria-selected", b === btn ? "true" : "false"));
      cache[item.file] = cache[item.file] || (await getJSON("data/" + item.file));
      showTrace(cache[item.file]);
    };
    index.forEach((item, i) => {
      const b = document.createElement("button");
      b.type = "button"; b.setAttribute("role", "tab");
      b.innerHTML = `${esc(SCENARIO_LABEL[item.scenario] || item.scenario)}<span class="sys">${esc(SYSTEM_LABEL[item.system])}</span>`;
      b.addEventListener("click", () => select(item, b));
      tabs.appendChild(b);
      if (i === 0) select(item, b);
    });
  }

  // --------------------------------------------------------------- tables
  const FAULT_ROWS = [["kill", "Agent killed mid-node"], ["hang", "Tool hangs past timeout"], ["malformed", "Malformed tool output"],
    ["coordinator_crash", "Coordinator restart"], ["none", "No fault"]];

  function faultTable(fs) {
    let h = `<thead><tr><th>Injected fault</th><th class="sys">System</th><th>Workflows completed</th><th>Completed with every record written exactly once</th>` +
      `<th>Node runs repeated</th><th>Already completed nodes run again</th><th>Recovery time p50 / p95 (ms)</th><th>Duplicate writes</th></tr></thead><tbody>`;
    FAULT_ROWS.forEach(([key, label]) => {
      const sc = fs[key];
      if (!sc) return;
      ["orchestrator", "baseline"].forEach((sys, i) => {
        const a = sc[sys];
        const rec = key === "coordinator_crash" ? a.resume_to_done_ms : a.recovery_ms;
        const unrec = a.unrecoverable_workflows ? ` <span title="The fault repeats on every attempt">(${a.unrecoverable_workflows} cannot be recovered)</span>` : "";
        h += `<tr class="${sys === "orchestrator" ? "orch" : "base pair-end"}">` +
          (i === 0 ? `<th rowspan="2" scope="rowgroup">${label}</th>` : "") +
          `<td class="sys">${sys}</td><td>${a.completed} / ${a.workflows}${i === 0 ? unrec : ""}</td>` +
          `<td>${a.exactly_once_correct} / ${a.workflows}</td>` +
          `<td>${num(a.reexecuted_nodes_total)}</td>` +
          `<td class="${a.completed_nodes_rerun_total ? "bad" : "good"}">${num(a.completed_nodes_rerun_total)}</td>` +
          `<td>${rec && rec.n ? num(rec.p50, 1) + " / " + num(rec.p95, 1) : "n/a"}</td>` +
          `<td class="${a.duplicate_side_effects ? "bad" : "good"}">${num(a.duplicate_side_effects)}</td></tr>`;
      });
    });
    h += `</tbody><caption>Recovery time runs from the moment the fault fires until the affected node is complete again. For a hung tool it includes the 250 ms timeout. For the coordinator restart it runs from resume until the workflow is done.</caption>`;
    $("fault-table").innerHTML = h;
  }

  function cycleTable(c) {
    let h = `<thead><tr><th>System</th><th>Cycles reported</th><th>Nodes run before stopping</th><th>Workflows left with partial writes</th></tr></thead><tbody>`;
    ["orchestrator", "baseline"].forEach((sys) => {
      const a = c[sys];
      h += `<tr class="${sys === "orchestrator" ? "orch" : "base"}"><td class="sys">${sys}</td><td>${a.cycles_detected} / ${a.workflows}</td>` +
        `<td>${num(a.nodes_executed_before_stop)}</td><td class="${a.workflows_with_partial_side_effects ? "bad" : "good"}">${a.workflows_with_partial_side_effects}</td></tr>`;
    });
    $("cycle-table").innerHTML = h + `</tbody><caption>A workflow with a cycle has no valid execution. The orchestrator rejects it at submission; the baseline runs what it can and then stalls.</caption>`;
  }

  function loadTable(l) {
    let h = `<thead><tr><th>Run</th><th>Workflows</th><th>Wall time (s)</th><th>Workflows / s</th><th>Completed</th><th>Duplicate writes</th></tr></thead><tbody>`;
    [["no_faults", "No faults"], ["mixed_faults", "Faults in most workflows"]].forEach(([k, label]) => {
      const a = l[k];
      const unrec = a.unrecoverable_workflows ? ` (${a.unrecoverable_workflows} cannot be recovered)` : "";
      h += `<tr><td>${label}</td><td>${a.concurrent_workflows}</td><td>${num(a.wall_s, 2)}</td><td>${num(a.workflows_per_s, 1)}</td>` +
        `<td title="${unrec.trim()}">${a.completed} / ${a.workflows}</td><td class="${a.duplicate_side_effects ? "bad" : "good"}">${a.duplicate_side_effects}</td></tr>`;
    });
    const m = l.mixed_faults.fault_mix;
    $("load-table").innerHTML = h + `</tbody><caption>One coordinator, six agent processes. Fault mix in the second run: ${m.kill} kills, ${m.malformed} malformed outputs, ${m.hang} hangs, ${m.none} clean; ${l.mixed_faults.unrecoverable_workflows} of the faults repeat on every attempt and cannot be recovered.</caption>`;
  }

  const STRATEGY_LABEL = { react: "ReAct", planner_executor: "Planner-executor", reflection: "Reflection loop", multi_agent_delegation: "Multi-agent delegation" };

  function plannerTable(el, p, caption) {
    let h = `<thead><tr><th>Strategy</th><th>Tasks solved</th><th>Model calls per task</th><th>Tool calls per task</th><th>Input tokens</th><th>Output tokens</th><th>Cost per task (USD)</th><th>Latency p50 (ms)</th></tr></thead><tbody>`;
    Object.entries(p.strategies).forEach(([k, a]) => {
      h += `<tr><td>${STRATEGY_LABEL[k] || k}</td><td>${a.success} / ${a.tasks} (${pct(a.success_rate)})</td><td>${num(a.llm_calls_mean, 2)}</td><td>${num(a.tool_calls_mean, 2)}</td>` +
        `<td>${num(a.input_tokens_mean)}</td><td>${num(a.output_tokens_mean)}</td><td>${num(a.cost_usd_mean, 4)}</td><td>${num(a.latency_ms.p50)}</td></tr>`;
    });
    el.innerHTML = h + `</tbody><caption>${caption}</caption>`;
  }

  function sensTable(rows) {
    const keys = Object.keys(STRATEGY_LABEL);
    let h = `<thead><tr><th>Simulated chance that one tool-call decision is wrong</th>${keys.map((k) => `<th>${STRATEGY_LABEL[k]}</th>`).join("")}</tr></thead><tbody>`;
    rows.forEach((r) => { h += `<tr><td>${pct(r.wrong_rate)}</td>${keys.map((k) => `<td>${pct(r[k].success_rate)}</td>`).join("")}</tr>`; });
    $("sens-table").innerHTML = h + `</tbody><caption>Scripted model (deterministic simulation). The same error rate is applied to every strategy.</caption>`;
  }

  async function init() {
    legend();
    let res;
    try { res = await getJSON("data/results.json"); } catch (e) {
      $("facts").textContent = "No results found. Run bench/run_benchmark.py to produce data/results.json.";
      return;
    }
    const fs = res.fault_scenarios, ds = res.meta.dataset, k = fs.kill;
    $("facts").innerHTML = `Measured on ${ds.tasks} seeded workflows (${num(ds.nodes)} nodes) with real worker processes: ` +
      `when an agent was killed mid-node the orchestrator repeated <b>${num(k.orchestrator.reexecuted_nodes_total)}</b> node runs and wrote ` +
      `<b>${k.orchestrator.duplicate_side_effects}</b> duplicate records. A baseline that restarts the workflow repeated ` +
      `<b>${num(k.baseline.reexecuted_nodes_total)}</b> and wrote <b>${k.baseline.duplicate_side_effects}</b>.`;
    $("results-note").innerHTML = `${ds.tasks} workflows per fault, one fault each, dataset seed ${ds.seed}. Baseline: one agent, one node at a time, ` +
      `no checkpoints, restart from the first node on any failure, same timeout and same number of tries. ` +
      `<b>No model is involved in these numbers.</b>`;
    faultTable(fs); cycleTable(fs.cycle); loadTable(res.load);

    const p = res.planners;
    $("scripted-flag").innerHTML = `<b>Scripted model (deterministic simulation).</b> The table below was produced without a real model. ` +
      `A seeded stand-in returns the correct tool call and gets each decision wrong ${pct(p.scripted_params.wrong_rate)} of the time ` +
      `(${pct(p.scripted_params.error_rate)} of calls fail outright; a critique call catches ${pct(p.scripted_params.critic_detect_rate)} of wrong steps). ` +
      `Tokens are estimated from real prompt text, latency from a fixed formula.`;
    plannerTable($("planner-table"), p, `Scripted model (deterministic simulation), ${p.tasks} tasks. Cost uses list prices of $${p.price_usd_per_1m_tokens.input} / $${p.price_usd_per_1m_tokens.output} per million tokens.`);
    sensTable(p.sensitivity_to_wrong_rate);

    try {
      const b = (await getJSON("data/results_bedrock.json")).planners;
      $("bedrock-flag").innerHTML = `<b>Real model: ${esc(b.model)} on Amazon Bedrock.</b> ${b.tasks} tasks from the same benchmark${b.stopped_by_time_limit ? ` (${b.tasks_requested} were planned; Bedrock throttling stopped the run early)` : ""}, ` +
        `one run per task, temperature 0. Total spend $${num(b.total_cost_usd, 2)}. Token counts and call latency are as reported by Bedrock.`;
      plannerTable($("bedrock-table"), b, `${esc(b.model)}, ${b.tasks} tasks. Latency for strategies that run steps in parallel is the critical path over measured call latencies.`);
    } catch (e) {
      $("bedrock-flag").className = "source-flag simulated";
      $("bedrock-flag").innerHTML = "<b>Bedrock results: not yet run.</b> Run bench/run_bedrock.sh to add real-model numbers.";
      $("bedrock-table").parentElement.style.display = "none";
    }
    $("foot").textContent = `Results generated ${res.meta.generated_at} on ${res.meta.platform}, Python ${res.meta.python}, ${res.meta.cpu_count} CPUs.`;
    if (res.recorded_traces) initTraces(res.recorded_traces.traces);
  }
  init();
})();
