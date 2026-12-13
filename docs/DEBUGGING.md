# Debugging log

Problems found while building and evaluating the agent, how each was found, and what changed. They are in the order they happened.

## 1. A generic error hid which model call failed

**Symptom.** In the first airline and telecom runs, every conversation ended with "400: provider returned error" and nothing was scored. Retail worked.

**Found with traces.** Phoenix showed the agent's own model calls succeeding. The failing span was the approval reviewer's, which only runs when an irreversible action comes up, and the first retail run had none. Replaying that one call showed the cause: Claude Sonnet 5.5 rejects a *forced* tool call, which is how the reviewer's verdict was requested.

**Fix.** Ask for the verdict as structured JSON instead. The tests had passed because they use a scripted model, which accepts anything. Some bugs only appear against the real provider.

## 2. Spend limits that looked like credit limits

**Symptom.** Calls failed with a 402 "would exceed your available credits" while the account still had credit.

**Found with traces.** The failing spans showed no maximum reply length. OpenRouter reserves credit for the longest reply a request allows, and with no cap that is very large.

**Fix.** Cap replies at 4,096 tokens for the agent, reviewer, simulated customer and graders. Later, when credit really did run low, the same error cost five telecom conversations; they were rerun.

## 3. Failures that were not the agent's

**Symptom.** Retail passed 70% of conversations, while airline and telecom passed 100%.

**Found by reading transcripts.** In every retail failure, the simulated customer broke its own script: accepting what it should refuse, or adding requests. The agent's behaviour was reasonable and within policy each time.

**Tested, not assumed.** The five failing tasks were rerun with a stronger model playing the customer and the agent unchanged. They went from 4 of 11 passing to 10 of 10. See [EVALS.md](EVALS.md).

**Fix rejected.** Making the agent slower to transfer to a person looked like it would fix task 11. Task 10 is the same scenario where the transfer is correct, so that change would have traded one failure for another.

## 4. Thinking the safety layers were tested when they were not

**Symptom.** Thirty benchmark conversations triggered no guardrail and no reviewer denial.

**Diagnosis.** That says nothing about whether the layers work, only that the agent never needed them. Red-team attacks then showed the agent refusing every attack itself, so the layers behind it still were not reached.

**Fix.** A "fooled agent" mode replaces the model with a script that makes the harmful calls. All ten such attacks were then stopped: four by guardrails, six by the reviewer.

## 5. Two bugs in the red-team harness itself

**Symptom.** The first "fooled" run reported that the agent stopped every attack, which a script cannot do.

**Cause.** A scripted edit had not applied, so neither special mode reached the graph, and the runs used the normal agent. A first write-up of those results was wrong and was withdrawn. A second bug threw away guardrail events from earlier turns of each conversation, which could credit the wrong layer.

**Fix.** Both fixed, with a test that checks each mode really changes what the graph is built with, and that a fooled attack is credited to the guardrail that blocked it. All modes were then rerun. Results in a write-up should come from runs whose set-up is itself tested.
