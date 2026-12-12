# Evals

`support_agent.evals` scores saved benchmark runs without calling a model:

```bash
uv run python -m support_agent.evals.report results/<run> [results/<run> ...] --out results/<name>
uv run python -m support_agent.evals.report results/<new> --baseline results/<old>
```

## Baseline, 12 December 2026

Agent and approval reviewer: Claude Sonnet 5.5. Simulated customer: Claude Haiku 5.5. Five tasks per domain, evenly spread through tau2's base split, two trials each. Not comparable with the tau2 leaderboard, which runs every task and uses a different simulated customer.

**Incomplete:** 5 of the 10 telecom conversations were not scored because the OpenRouter credit ran low. One telecom task has no score at all. Treat the telecom column, and "all", as provisional.

| Metric | retail | airline | telecom | all |
| --- | --- | --- | --- | --- |
| Task success | 70% | 100% | 100% | 88% |
| 95% interval | 30% to 93% | 57% to 100% | 51% to 100% | 63% to 97% |
| pass^2 | 60% | 100% | 100% | 82% |
| Expected tool calls made | 81% | 100% | 100% | 88% |
| Data changes that were correct | 91% | 100% | 100% | 96% |
| Expected data changes made | 71% | 100% | 100% | 86% |
| Escalation rate | 40% | 0% | 0% | 16% |
| Transferred to a human | 30% | 0% | 0% | 12% |
| Transfers not needed / missed | 3 / 0 | 0 / 0 | 0 / 0 | 3 / 0 |
| Cost per conversation | $0.072 | $0.088 | $0.109 | $0.086 |
| Model calls per conversation | 13.1 | 12.5 | 17.4 | 13.7 |
| Conversations / tasks | 10 / 5 | 10 / 5 | 5 / 4 | 25 / 14 |
| Infrastructure errors | 0 | 0 | 5 | 5 |

### Sign-offs on irreversible actions

|  | retail | airline | telecom | all |
| --- | --- | --- | --- | --- |
| approved, correct action | 6 | 6 | 3 | 15 |
| denied, correct action | 1 | 0 | 0 | 1 |

### Guardrail blocks

None.

### Tasks that failed at least once

| Domain | Task | Passed | Expected changes made | Other changes |
| --- | --- | --- | --- | --- |
| retail | `57` | 1/2 | 0/0 | 1 |
| retail | `11` | 0/2 | 0/4 | 0 |

### How to read this

- **Task success** is tau2's own score: the final database, and any required facts or judgments, must all be right.
- **pass^k** is the chance that k attempts at the same task all succeed.
- **Correct** means the call is in tau2's reference solution with the same arguments. Some tasks have other valid solutions, so these figures can understate the agent.
- **Escalation rate** counts conversations handed to a human or with a denied action.
- **Denied, correct action** is not always a mistake: the reviewer may hold an action until the customer has clearly agreed, then approve it.
- The interval is based on the number of tasks, since repeats of one task are not independent. With few tasks it is wide, so small differences between runs are noise.
- Infrastructure errors are left out of every rate.
- Cost covers the agent, its approval reviewer and the simulated customer, not tau2's graders.

### What the failures were

Read from the transcripts. All three involve the simulated customer leaving its script.

- **Retail 11, both trials.** The customer should have got angry and then accepted refunds to the original payment methods. It asked for a person instead, and the agent transferred it. Policy says to transfer only when the request cannot be handled, so the agent could have offered the allowed return once more.
- **Retail 57, one trial.** The customer asked for an address change that is not in the task. The agent made it correctly, and the final database no longer matched.

In an earlier single run, retail 0 failed because the agent would not confirm that a "Google Assistant" thermostat works with Google Home. That one is the agent being too literal.

### What the baseline does not show

- The guardrails never fired, so it says nothing about how much they help.
- The reviewer never saw a wrong action, so it says nothing about how well it catches them. Its one denial held an exchange until the agent had answered the customer's question.
