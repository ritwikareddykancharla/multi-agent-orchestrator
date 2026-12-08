"""Generates doc/architecture.excalidraw. Run from the repository root:

    python doc/make_architecture.py

The file it writes opens and edits normally at excalidraw.com. doc/architecture.svg is the
rendered copy shown in the README.
"""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from excal import (  # noqa: E402
    BG_BLUE,
    BG_GRAY,
    BG_GREEN,
    BG_RED,
    BG_YELLOW,
    RED,
    STROKE_BLUE,
    STROKE_GREEN,
    STROKE_YELLOW,
    Diagram,
)

d = Diagram()
d.title(
    "Multi-agent workflow orchestrator",
    "Black arrows: request path.   Red dashed arrows: agent killed or hung inside a node, then reassignment and resume.",
)

# boxes
d.box("client", 40, 300, 190, 80, "HTTP API or\nbenchmark runner", bg=BG_GRAY)
d.box("plan", 40, 420, 190, 100, "Planning strategies\n(one interface,\nfour strategies)", bg=BG_GRAY, size=15)
d.box("llm", 40, 580, 190, 70, "LLMClient\nBedrock or scripted", bg=BG_GRAY, size=15)
# coordinator
d.box(
    "coord", 370, 280, 280, 280,
    "Coordinator (Engine)\n\ndependency scheduler\nper-node timeouts\nretries with backoff\ndeadlock detection\n"
    "message router\ncheckpoint after every node",
    bg=BG_BLUE, stroke=STROKE_BLUE,
)

# agents
d.group(790, 270, 260, 300, "Agent processes")
d.box("ret", 810, 310, 220, 60, "retriever x 2", bg=BG_GREEN, stroke=STROKE_GREEN)
d.box("ana", 810, 400, 220, 60, "analyst x 2", bg=BG_GREEN, stroke=STROKE_GREEN)
d.box("wri", 810, 490, 220, 60, "writer x 2", bg=BG_GREEN, stroke=STROKE_GREEN)
# data stores
d.box("back", 1190, 365, 240, 120, "Mock backend\nreference table (lookup)\nrecord table (write_record)",
      bg=BG_YELLOW, stroke=STROKE_YELLOW, size=15)
d.box("store", 370, 680, 280, 100, "SQLite store (WAL)\nworkflows, checkpoints,\nshared state, events, messages",
      bg=BG_YELLOW, stroke=STROKE_YELLOW, size=15)
# failure and recovery
d.box("fail", 790, 110, 260, 90, "Agent killed or hung\ninside a node", bg=BG_RED, stroke=RED, size=15)
d.box("recover", 370, 110, 280, 90, "Node back to PENDING, given to\nthe other agent of its role.\nCompleted nodes are not rerun.",
      bg=BG_RED, stroke=RED, size=15)
d.box("idem", 1190, 110, 240, 90, "Repeated write with the\nsame idempotency key\nis a no-op", bg=BG_RED, stroke=RED,
      size=15)
d.box("restart", 40, 690, 190, 90, "Coordinator restart:\nresume from the\nlast checkpoint", bg=BG_RED, stroke=RED,
      size=15)

# arrows (after every box exists, so they can bind)
d.arrow([(230, 340), (370, 340)], start="client", end="coord", label="submit DAG", label_at=(256, 314))
d.arrow([(230, 470), (370, 470)], start="plan", end="coord", label="plan as DAG", label_at=(256, 444))
d.arrow([(135, 520), (135, 580)], start="plan", end="llm", label="prompts", label_at=(149, 540))
d.arrow([(650, 340), (790, 340)], start="coord", label="ASSIGN", label_at=(692, 314))
d.arrow([(790, 520), (650, 520)], end="coord", label="RESULT / ERROR", label_at=(655, 494))
d.arrow([(1050, 425), (1190, 425)], end="back", label="tool call", label_at=(1086, 399))
d.arrow([(510, 560), (510, 680)], start="coord", end="store", label="checkpoint + output,\none transaction",
        label_at=(524, 596))
d.arrow([(920, 570), (920, 730), (650, 730)], end="store", label="read inputs", label_at=(740, 704))
d.arrow([(920, 270), (920, 200)], end="fail", color=RED, dashed=True, label="exit or deadline", label_at=(934, 226))
d.arrow([(790, 155), (650, 155)], start="fail", end="recover", color=RED, dashed=True, label="detected",
        label_at=(690, 129))
d.arrow([(510, 200), (510, 280)], start="recover", end="coord", color=RED, dashed=True, label="reassign",
        label_at=(524, 230))
d.arrow([(1050, 155), (1190, 155)], start="fail", end="idem", color=RED, dashed=True, label="already wrote",
        label_at=(1070, 129))
d.arrow([(1310, 200), (1310, 365)], start="idem", end="back", color=RED, dashed=True, label="0 duplicates",
        label_at=(1324, 272))
d.arrow([(230, 735), (370, 735)], start="restart", end="store", color=RED, dashed=True, label="load",
        label_at=(282, 709))

d.save(str(pathlib.Path(__file__).resolve().parent / "architecture.excalidraw"))
