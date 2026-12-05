# Related work (draft text for the new paper)

Citation keys refer to `integration/references_checked.bib`.

**Where multi-agent systems fail.** MAST [mast] annotated traces from seven frameworks and attributes about a third of failures (32.3% in its current version) to inter-agent misalignment. This is the failure class a handoff gate targets. MAST, like our gate, is a measurement of failures. Unlike our gate, it is applied after the fact, not before the downstream agent runs.

**Scoring or intercepting handoffs before execution.** Four recent systems act at the same point as our gate.
- AgentAsk [agentask] trains a small clarification policy with reinforcement learning. The policy decides at each inter-agent edge whether to ask a question, and it is evaluated on coding benchmarks among others. Our live AgentAsk-style arm only approximates it with a prompt, so it should not be read as a reproduction.
- Maat [maat] checks handoffs against a versioned contract with no language model in the loop. It is the closest deterministic counterpart to our "deterministic check" arm, which also outperformed the learned gate in our live evaluation.
- AgentForesight [agentforesight] trains an auditor that issues a continue-or-alarm verdict at every step of a trajectory.
- Speculative Uncertainty [speculativeuncertainty] scores a coding agent's actions with a small draft model and vetoes them before execution.

Our contribution differs from these in two ways. First, it measures what cheap, model-free structural features can detect when labels come from deterministic corruption. Second, it reports when such a gate fails, rather than proposing a stronger learned gate.

**Process reward models.** Step-level PRMs were introduced for mathematical reasoning [verifystep] and later trained from automatic rollouts [mathshepherd]. Agent PRMs score an agent's own decisions: Choudhury's AgentPRM and InversePRM [choudhury_agentprm], and the separate AgentPRM of Xi et al. [xi_agentprm]. MASPRM [masprm] scores inter-agent transcripts using MCTS-derived values and reports transfer across datasets and agent LLMs without retraining. Our labels need no rollouts. The price is that, under the discard policy, they coincide with corruption status (Section X). We therefore also report outcome-based (robust-positive) labels.

**Fault injection into messages.** Injecting errors into inter-agent messages to study robustness predates this work: AutoInject in [resilience_faulty], MAS-FIRE [masfire], and the communication-fault study of [messagesgowrong]. Our contrastive corruption uses the same idea for a different purpose: generating training labels.

**Context sufficiency.** Sufficient Context [sufficientcontext] separates RAG errors caused by insufficient context from errors where the context was sufficient but unused. We ask the analogous question for agent handoffs. Recent work on constraint erosion in handoffs [mustmaybe] describes the kind of semantic loss that, in our results, cheap structural features do not detect.
