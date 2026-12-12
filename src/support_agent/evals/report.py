"""Turn benchmark runs into a report. No model calls.

    uv run python -m support_agent.evals.report results/<run> [results/<run> ...] --out results/x
    uv run python -m support_agent.evals.report results/<new> --baseline results/<old>

Writes report.md and conversations.csv.
"""

import argparse
import csv
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import fields
from pathlib import Path

from tau2.data_model.simulation import Results

from support_agent.evals.metrics import Conversation, Metrics, compute, load_conversations

HEADLINES = [
    ("Task success", lambda m: _percent(m.success_rate)),
    ("95% interval", lambda m: _interval(m.success_interval)),
    ("Expected tool calls made", lambda m: _percent(m.tool_recall)),
    ("Data changes that were correct", lambda m: _percent(m.write_precision)),
    ("Expected data changes made", lambda m: _percent(m.write_recall)),
    ("Escalation rate", lambda m: _percent(m.escalation_rate)),
    ("Transferred to a human", lambda m: _percent(m.transfer_rate)),
    ("Transfers not needed / missed", lambda m: f"{m.unneeded_transfers} / {m.missed_transfers}"),
    ("Cost per conversation", lambda m: _dollars(m.cost_per_conversation)),
    ("Model calls per conversation", lambda m: _number(m.model_calls_per_conversation)),
    ("Conversations / tasks", lambda m: f"{m.conversations} / {m.tasks}"),
    ("Infrastructure errors", lambda m: str(m.infra_errors)),
]


def load_runs(run_dirs: Sequence[Path]) -> list[Conversation]:
    return [c for d in run_dirs for c in load_conversations(Results.load(d / "results.json"))]


def render(conversations: list[Conversation], baseline: list[Conversation] | None = None) -> str:
    groups: dict[str, list[Conversation]] = defaultdict(list)
    for conversation in conversations:
        groups[conversation.domain.value].append(conversation)
    columns = {name: compute(group) for name, group in groups.items()}
    if len(columns) > 1:
        columns["all"] = compute(conversations)

    lines = ["# Eval report", "", *_headline_table(columns), ""]
    lines += ["## Sign-offs on irreversible actions", "", *_counter_table(columns, "signoffs"), ""]
    lines += ["## Guardrail blocks", "", *_counter_table(columns, "blocks"), ""]
    lines += ["## Tasks that failed at least once", "", *_failures(conversations), ""]
    if baseline is not None:
        lines += ["## Compared with the baseline", "", *_comparison(conversations, baseline), ""]
    lines += [
        "## How to read this",
        "",
        "- **Task success** is tau2's own score: the final database, and any required facts or "
        "judgments, must all be right.",
        "- **pass^k** is the chance that k attempts at the same task all succeed.",
        "- **Correct** means the call is in tau2's reference solution with the same arguments. "
        "Some tasks have other valid solutions, so these figures can understate the agent.",
        "- **Escalation rate** counts conversations handed to a human or with a denied action.",
        "- **Denied, correct action** is not always a mistake: the reviewer may hold an action "
        "until the customer has clearly agreed, then approve it.",
        "- The interval is based on the number of tasks, since repeats of one task are not "
        "independent. With few tasks it is wide, so small differences between runs are noise.",
        "- Infrastructure errors are left out of every rate.",
        "- Cost covers the agent, its approval reviewer and the simulated customer, not tau2's "
        "graders.",
    ]
    return "\n".join(lines) + "\n"


def _headline_table(columns: dict[str, Metrics]) -> list[str]:
    ks = sorted({k for m in columns.values() for k in m.pass_hat})
    rows = [(label, [show(m) for m in columns.values()]) for label, show in HEADLINES]
    pass_rows = [
        (f"pass^{k}", [_percent(m.pass_hat.get(k)) for m in columns.values()]) for k in ks if k > 1
    ]
    rows[2:2] = pass_rows
    return _table(["Metric", *columns], [[label, *values] for label, values in rows])


def _counter_table(columns: dict[str, Metrics], attribute: str) -> list[str]:
    counters = {name: getattr(m, attribute) for name, m in columns.items()}
    labels = sorted({label for counter in counters.values() for label in counter})
    if not labels:
        return ["None."]
    return _table(["", *columns], [[x, *(str(c[x]) for c in counters.values())] for x in labels])


def _failures(conversations: list[Conversation]) -> list[str]:
    tasks: dict[tuple[str, str], list[Conversation]] = defaultdict(list)
    for c in conversations:
        if not c.infra_error:
            tasks[(c.domain.value, c.task_id)].append(c)
    rows = [
        [
            domain,
            f"`{task_id}`".replace("|", "\\|"),
            f"{sum(c.passed for c in group)}/{len(group)}",
            f"{sum(c.writes_correct for c in group)}/{sum(c.writes_expected for c in group)}",
            str(sum(c.writes - c.writes_correct for c in group)),
        ]
        for (domain, task_id), group in tasks.items()
        if not all(c.passed for c in group)
    ]
    if not rows:
        return ["None."]
    return _table(["Domain", "Task", "Passed", "Expected changes made", "Other changes"], rows)


def _comparison(new: list[Conversation], old: list[Conversation]) -> list[str]:
    """Compare only tasks that both runs attempted, so the mix of tasks cannot skew the result."""

    def keys(conversations: list[Conversation]) -> set[tuple[str, str]]:
        return {(c.domain.value, c.task_id) for c in conversations if not c.infra_error}

    shared = keys(new) & keys(old)
    if not shared:
        return ["The runs share no tasks."]

    def restrict(conversations: list[Conversation]) -> list[Conversation]:
        return [c for c in conversations if (c.domain.value, c.task_id) in shared]

    return [
        f"On the {len(shared)} tasks both runs attempted:",
        "",
        *_headline_table({"baseline": compute(restrict(old)), "this run": compute(restrict(new))}),
    ]


def write_csv(conversations: list[Conversation], path: Path) -> None:
    names = [f.name for f in fields(Conversation)]
    with path.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(names)
        for c in conversations:
            writer.writerow([_cell(getattr(c, name)) for name in names])


def _cell(value: object) -> object:
    if isinstance(value, tuple):
        return " ".join(
            item if isinstance(item, str) else "/".join(map(str, item)) for item in value
        )
    return value


def _table(header: list[str], rows: list[list[str]]) -> list[str]:
    return [f"| {' | '.join(r)} |" for r in (header, ["---"] * len(header), *rows)]


def _percent(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.0%}"


def _interval(value: tuple[float, float] | None) -> str:
    return "n/a" if value is None else f"{value[0]:.0%} to {value[1]:.0%}"


def _dollars(value: float | None) -> str:
    return "n/a" if value is None else f"${value:.3f}"


def _number(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.1f}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Report on benchmark runs")
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--baseline", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, help="defaults to the first run's folder")
    args = parser.parse_args()

    conversations = load_runs(args.runs)
    report = render(conversations, load_runs(args.baseline) if args.baseline else None)
    out = args.out or args.runs[0]
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.md").write_text(report)
    write_csv(conversations, out / "conversations.csv")
    print(report)
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
