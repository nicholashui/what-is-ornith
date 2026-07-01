# Ornith-1.0: A Comprehensive Guide to Self-Improving Agentic Coding Models

**From Theoretical Foundations to Production Deployment**

*First Edition - July 2026*

---

## About This Book

This book provides a thorough exploration of Ornith-1.0, the family of open-source self-improving agentic coding language models released by DeepReinforce in June 2026. It covers everything from the theoretical foundations of reinforcement learning for language models, through the novel self-scaffolding training methodology, to practical deployment in production systems and agent frameworks.

Whether you are a researcher studying the frontiers of reinforcement learning for code generation, an engineer deploying models in production, or a developer building agentic workflows, this book provides the depth and practical guidance you need.

---

## Table of Contents

- [Chapter 1: Introduction and Historical Context](#chapter-1-introduction-and-historical-context)
- [Chapter 2: Theoretical Foundations](#chapter-2-theoretical-foundations)
- [Chapter 3: The Self-Scaffolding Innovation](#chapter-3-the-self-scaffolding-innovation)
- [Chapter 4: Training Methodology](#chapter-4-training-methodology)
- [Chapter 5: The Ornith Model Family](#chapter-5-the-ornith-model-family)
- [Chapter 6: Performance and Benchmarks](#chapter-6-performance-and-benchmarks)
- [Chapter 7: Getting Started - Local Inference](#chapter-7-getting-started---local-inference)
- [Chapter 8: Production Serving](#chapter-8-production-serving)
- [Chapter 9: Agent Framework Integration](#chapter-9-agent-framework-integration)
- [Chapter 10: Building Agentic Workflows](#chapter-10-building-agentic-workflows)
- [Chapter 11: Advanced Topics](#chapter-11-advanced-topics)
- [Chapter 12: Limitations, Community Feedback, and Future Directions](#chapter-12-limitations-community-feedback-and-future-directions)
- [Appendix A: Complete API Reference](#appendix-a-complete-api-reference)
- [Appendix B: Troubleshooting Guide](#appendix-b-troubleshooting-guide)
- [Appendix C: Citations and Resources](#appendix-c-citations-and-resources)

---


## Chapter 1: Introduction and Historical Context

### 1.1 The Evolution of AI-Assisted Software Engineering

The story of artificial intelligence in software engineering spans decades, but the pace of transformation has accelerated dramatically since the introduction of large language models (LLMs) capable of understanding and generating code. From early autocomplete systems to fully autonomous coding agents, the trajectory reveals a consistent theme: each generation of models not only writes better code but increasingly understands the broader context of software development - including testing, debugging, deployment, and system architecture.

The earliest code-generation models treated programming as a sequence prediction problem. Given a prefix of tokens, the model predicted the next token. GitHub Copilot, powered by OpenAI Codex (a descendant of GPT-3 fine-tuned on public code repositories), introduced millions of developers to the concept of AI pair programming in 2021. While revolutionary at the time, these early systems operated at the level of individual functions or code snippets. They had no understanding of project-wide context, could not execute code to verify correctness, and operated in a purely generative mode without iterative refinement.

The next wave brought models that could reason about entire files and multi-file changes. ChatGPT (GPT-3.5, then GPT-4) demonstrated that models could understand bug reports, generate patches, and explain complex code. However, these models still operated in a single-turn paradigm: the human provided context, the model responded, and any iteration required manual re-prompting.

The transition to agentic coding models in 2024-2025 represented a paradigm shift. Rather than generating a single response, these models could plan multi-step solutions, execute code in sandboxed environments, observe results, and iterate. Systems like SWE-Agent, OpenHands (formerly OpenDevin), and Claude's computer-use capabilities demonstrated that LLMs could function as autonomous software engineers when equipped with the right tools and scaffolding.

### 1.2 The Scaffolding Problem

A critical insight emerged from the agentic coding era: the quality of a model's output depends heavily on the scaffolding - the orchestration logic, prompt templates, tool configurations, and verification procedures that surround it. Two identical models could produce wildly different results depending on whether they were embedded in a well-designed agent harness or a naive single-turn loop.

This observation led to an arms race in harness engineering. Companies and researchers invested heavily in crafting the perfect system prompts, designing multi-step verification pipelines, and building sophisticated tool-use frameworks. The scaffolding became as important as the model itself.

But this approach had fundamental limitations:

1. **Brittleness**: Hand-crafted scaffolds work well for anticipated task types but fail on novel problems.
2. **Lack of adaptability**: A scaffold optimized for web development may be suboptimal for systems programming or data science.
3. **Human bottleneck**: Every new task category required expert human engineering to design appropriate orchestration logic.
4. **Static nature**: The scaffold could not improve based on experience with actual tasks.

These limitations posed a fundamental question: Could a model learn to generate its own scaffolding?

### 1.3 DeepReinforce and the Ornith Project

DeepReinforce, the research laboratory behind Ornith, approached this question from first principles. Founded with the mission of advancing reinforcement learning techniques for language models, the team had deep expertise in both RL training infrastructure and the practical challenges of deploying coding agents.

The Ornith project (named after the Greek root "ornis" meaning bird, symbolizing the ability to both navigate complex terrains and build elaborate nests/scaffolds) began in early 2026 with a clear hypothesis: if a model could be trained to jointly optimize both the scaffold and the solution, the resulting system would be more robust, more adaptable, and more capable than any fixed-scaffold approach.

On June 25-26, 2026, DeepReinforce released Ornith-1.0, the first family of models to fully implement this self-scaffolding paradigm. The release included four model variants spanning from 9 billion to 397 billion parameters, all under the MIT license, immediately establishing Ornith as the most capable open-source option for agentic coding tasks.

### 1.4 What Makes Ornith Different

Ornith-1.0 is not merely another code-generating language model. It represents a new category: a self-improving agentic model that learns to design its own cognitive tools during training. The key differentiators are:

**Self-Scaffolding Training**: Unlike conventional models that are trained to produce solutions given a fixed prompt/harness, Ornith is trained using a two-stage RL process where the model learns to generate both the solution AND the task-specific harness that guides that solution. The reward signal propagates to both stages, creating a feedback loop where scaffolds evolve toward higher-reward trajectories.

**Robust Reward Hacking Defenses**: Self-improving systems face unique safety challenges - if a model can modify its own evaluation criteria, it may find shortcuts that game the reward without genuinely solving problems. Ornith implements a three-layer defense system (immutable trust boundaries, deterministic monitors, and frozen LLM judge vetoes) that prevents the model from manipulating its training signal.

**Efficient Asynchronous Training**: Ornith uses a pipeline-RL strategy that overlaps rollout generation with policy updates, making training significantly more efficient than synchronous approaches. A staleness-weighted GRPO loss function ensures that slightly off-policy data can still contribute useful gradients while highly stale data is automatically discarded.

**Open and Practical**: All four model variants are released under MIT license with full serving recipes for vLLM, SGLang, llama.cpp, and Ollama. The 9B model runs on consumer hardware with GGUF quantization, while the 397B flagship achieves state-of-the-art results on established benchmarks.

### 1.5 The Significance of Open-Source Agentic Models

The release of Ornith-1.0 is significant not only for its technical contributions but also for its impact on the broader ecosystem. Prior to Ornith, the most capable agentic coding models were proprietary: Claude (Anthropic), GPT-4/o1 (OpenAI), and Gemini (Google). While these models demonstrated impressive capabilities, their closed nature limited:

- **Reproducibility**: Researchers could not verify claims about training methodology or benchmark results.
- **Customization**: Developers could not fine-tune models for specific domains or coding styles.
- **Privacy**: All code had to be sent to third-party APIs, making adoption impossible in many enterprise contexts.
- **Cost**: API pricing made large-scale agentic workflows prohibitively expensive.

Ornith addresses all of these concerns. The MIT license allows unrestricted commercial use. The model weights are freely available on Hugging Face. Multiple serving backends are supported. And the 9B variant makes local, fully private deployment feasible on a single GPU or even CPU-only hardware.

### 1.6 Who This Book Is For

This book serves multiple audiences:

- **ML Researchers**: Chapters 2-4 provide detailed coverage of the theoretical foundations, the self-scaffolding innovation, and the training methodology, including full mathematical formulations of the loss functions and training algorithms.
- **ML Engineers**: Chapters 5-8 cover the model family specifications, benchmark analysis, local inference setup, and production serving configurations.
- **Application Developers**: Chapters 9-11 focus on agent framework integration, building agentic workflows, and advanced topics like fine-tuning and hybrid architectures.
- **Technical Leaders**: Chapter 12 discusses limitations, community reception, and future directions, providing the context needed for strategic technology decisions.

### 1.7 How to Read This Book

The book is structured to be read linearly, with each chapter building on the previous ones. However, experienced practitioners may wish to jump directly to specific chapters:

- If you want to start using Ornith immediately, go to Chapter 7 (Local Inference) or Chapter 8 (Production Serving).
- If you are primarily interested in the research contributions, Chapters 3-4 provide the core technical novelty.
- If you are building agent systems, Chapters 9-10 provide integration patterns and workflow designs.

Code examples throughout the book are complete and reproducible. They use the recommended sampling parameters (temperature=0.6, top_p=0.95, top_k=20) unless otherwise noted.

### 1.8 The Broader Landscape of Agentic AI (June 2026)

To fully appreciate Ornith's contribution, it helps to understand the competitive landscape at the time of its release. By mid-2026, several major players had released models targeting the agentic coding space.

#### 1.8.1 Proprietary Models

**Claude (Anthropic)**: The Claude series, culminating in Opus 4.7 and 4.8, established the benchmark for agentic coding capability. Claude's computer-use feature, combined with its strong reasoning and instruction-following abilities, made it the de facto choice for production agent systems. However, its proprietary nature, per-token pricing, and requirement to send code to Anthropic's servers limited adoption in privacy-sensitive environments.

**GPT-4o and o1/o3 (OpenAI)**: OpenAI's models continued to evolve, with o1 and o3 series focusing on extended reasoning. While strong at general coding tasks, they were less specifically optimized for agentic multi-turn workflows than Claude or Ornith.

**Gemini (Google DeepMind)**: Gemini models offered strong multimodal capabilities but were less focused on agentic software engineering than Ornith or Claude. Their main advantage lay in integration with Google's ecosystem.

#### 1.8.2 Open-Source Models

**DeepSeek-V4-Pro**: The largest and most capable open model prior to Ornith, DeepSeek-V4-Pro demonstrated that open models could approach proprietary performance. However, it lacked the specialized self-scaffolding training that gives Ornith its agentic edge.

**Qwen 3.5/3.6 (Alibaba)**: Serving as base models for Ornith, the Qwen series offered strong general capabilities. However, without Ornith's RL training, they scored significantly lower on agentic benchmarks.

**GLM-5.2 (Zhipu AI)**: A 744B parameter model focused on general capabilities, competitive in many benchmarks but not specifically optimized for agentic coding workflows.

**Minimax-M3**: A 428B MoE model with strong general performance but without the specialized self-scaffolding that characterizes Ornith.

#### 1.8.3 Specialized Agent Models

**Composer 2 (Cursor)**: A proprietary model specifically designed for the Cursor IDE, representing a tightly-integrated approach to agentic software engineering. While powerful within its ecosystem, it was not available for general use.

**Terminus-4B**: Research demonstrating that even very small (4B parameter) models can perform meaningfully on agentic tasks, suggesting that the lower bound of useful model sizes continues to decrease.

The combination of strong base models (Qwen 3.5, Gemma 4), novel training methodology (self-scaffolding RL), and fully open release (MIT license, full weights, serving recipes) positioned Ornith uniquely in this landscape.

### 1.9 Reading This Book: Conventions and Notation

Throughout this book, we use the following conventions:

- **Code blocks** contain complete, runnable examples unless otherwise noted
- **Mathematical notation** uses standard LaTeX-style formatting
- **Model names** are written as `Ornith-1.0-9B` (with the version prefix)
- **Benchmark scores** are reported as percentages unless otherwise specified
- **"Self-scaffolding"** and "scaffold generation" are used interchangeably to refer to Ornith's core innovation
- **Token counts** refer to the model's native tokenizer (Qwen's tiktoken-based tokenizer for Qwen-based variants)

All code examples assume Python 3.10+ and the recommended library versions listed in Chapter 5.

---


## Chapter 2: Theoretical Foundations

### 2.1 Transformer Architecture for Code

The foundation upon which all modern language models are built is the Transformer architecture, introduced by Vaswani et al. in 2017 with the paper "Attention Is All You Need." Understanding the Transformer is essential for grasping how Ornith processes and generates code.

#### 2.1.1 Self-Attention Mechanism

The core innovation of the Transformer is the self-attention mechanism, which allows each token in a sequence to attend to all other tokens. For a code model, this means that a variable reference on line 500 can directly attend to its declaration on line 10, without the information needing to propagate through hundreds of intermediate positions (as would be required in recurrent architectures).

The attention computation for a single head is:

$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V$$

Where Q (queries), K (keys), and V (values) are linear projections of the input, and $d_k$ is the dimension of the key vectors. Multi-head attention extends this by running multiple attention operations in parallel:

$$\text{MultiHead}(Q, K, V) = \text{Concat}(\text{head}_1, \ldots, \text{head}_h)W^O$$

For code understanding, multi-head attention enables the model to simultaneously track multiple aspects: syntactic structure, data flow, control flow, and semantic meaning.

#### 2.1.2 Positional Encoding for Long Contexts

Ornith-1.0 supports a context window of 262,144 tokens (262K), which is critical for processing large codebases. This is achieved through Rotary Position Embedding (RoPE), which encodes positional information through rotation of the query and key vectors:

$$\text{RoPE}(x_m, m) = x_m e^{im\theta}$$

Where $m$ is the position and $\theta$ is a frequency parameter. RoPE has favorable properties for long contexts: it encodes relative positions naturally, extrapolates beyond training length with techniques like YaRN or NTK-aware scaling, and is computationally efficient.

The Qwen 3.5 base models used by Ornith employ YaRN (Yet another RoPE extensioN) to extend the effective context length from the base training window to 262K tokens without significant quality degradation.

#### 2.1.3 Feed-Forward Networks and Gating

Each Transformer layer includes a feed-forward network (FFN) that processes each token independently after attention. Modern architectures like Qwen 3.5 and Gemma 4 use gated FFN variants:

$$\text{FFN}(x) = W_2 \cdot (\text{SiLU}(W_1 x) \odot W_3 x)$$

Where SiLU is the Sigmoid Linear Unit activation and $\odot$ denotes element-wise multiplication. The gating mechanism ($W_3 x$) allows the network to selectively activate different features, improving capacity without increasing depth.

### 2.2 Mixture of Experts (MoE)

Three of the four Ornith variants (9B Dense being the exception) use or are based on architectures that leverage Mixture of Experts. Understanding MoE is critical for appreciating the efficiency/performance trade-offs in the Ornith family.

#### 2.2.1 MoE Concept

In a standard dense Transformer, every token passes through every parameter in every layer. In an MoE model, the feed-forward layers are replaced with multiple "expert" networks, and a routing mechanism selects which experts process each token. This allows the model to have a very large total parameter count (capacity) while only activating a fraction of those parameters for any given token (efficiency).

The MoE layer computation is:

$$\text{MoE}(x) = \sum_{i=1}^{N} g_i(x) \cdot E_i(x)$$

Where $E_i$ are the expert networks, $g_i(x)$ are the routing weights (typically sparse, with only top-K experts having non-zero weights), and $N$ is the total number of experts.

#### 2.2.2 Routing Mechanisms

The router determines which experts process each token. The standard approach uses a learned linear layer followed by a top-K selection:

$$g(x) = \text{TopK}(\text{softmax}(W_r x), K)$$

For Ornith's MoE variants (35B and 397B), based on Qwen 3.5, the routing uses top-K=8 from a pool of experts, balancing between specialization (fewer active experts) and coverage (more experts for complex tokens).

#### 2.2.3 Dense vs. MoE Trade-offs

| Property | Dense (9B, 31B) | MoE (35B, 397B) |
|----------|----------------|-----------------|
| Active parameters per token | All | Subset (~top-8) |
| Total parameter count | Lower | Higher |
| Memory footprint | Predictable | Larger (all experts loaded) |
| Inference speed per token | Faster | Comparable or faster (less compute per token) |
| Training efficiency | Standard | Higher capacity per FLOP |
| Hardware requirements | Single GPU possible | More memory needed |

The Ornith-1.0-35B MoE model demonstrates the power of this approach: despite having "only" 35B total parameters, it outperforms much larger dense models (including Qwen 3.5-397B Dense) on several benchmarks because its expert routing specializes different experts for different coding subtasks.

### 2.3 Reinforcement Learning for Language Models

The training methodology behind Ornith relies heavily on reinforcement learning (RL). While most language models begin with supervised fine-tuning (SFT), Ornith's distinctive capabilities emerge from its RL training phase.

#### 2.3.1 From Supervised Learning to RL

In supervised fine-tuning, a model learns to imitate demonstrations:

$$\mathcal{L}_{\text{SFT}} = -\sum_{t} \log \pi_\theta(y_t | x, y_{<t})$$

This works well for learning basic patterns but has a fundamental limitation: it can only reproduce behaviors present in the training data. It cannot discover novel strategies or improve beyond the quality of its demonstrations.

Reinforcement learning overcomes this by allowing the model to explore and discover high-reward behaviors autonomously. Instead of imitating a fixed dataset, the model generates rollouts and receives reward signals based on the quality of those rollouts:

$$\mathcal{J}(\theta) = \mathbb{E}_{\tau \sim \pi_\theta}[R(\tau)]$$

Where $\tau$ is a trajectory (sequence of tokens/actions) sampled from the policy $\pi_\theta$, and $R(\tau)$ is the reward for that trajectory.

#### 2.3.2 Policy Gradient Methods

The foundational approach to optimizing RL objectives for language models is the policy gradient. The REINFORCE algorithm provides an unbiased gradient estimator:

$$\nabla_\theta \mathcal{J}(\theta) = \mathbb{E}_{\tau \sim \pi_\theta}[R(\tau) \nabla_\theta \log \pi_\theta(\tau)]$$

However, this estimator has high variance, leading to unstable training. Subtracting a baseline $b$ reduces variance without introducing bias:

$$\nabla_\theta \mathcal{J}(\theta) = \mathbb{E}_{\tau \sim \pi_\theta}[(R(\tau) - b) \nabla_\theta \log \pi_\theta(\tau)]$$

The choice of baseline is critical. PPO (Proximal Policy Optimization) uses a learned value function as the baseline and clips the policy ratio to prevent too-large updates. GRPO (Group Relative Policy Optimization), which Ornith uses, takes a different approach.

#### 2.3.3 GRPO: Group Relative Policy Optimization

GRPO, introduced in the DeepSeek-R1 paper ([arXiv:2501.12948](https://arxiv.org/abs/2501.12948)), eliminates the need for a separate value network by using group-relative baselines. Instead of training a critic to estimate state values, GRPO compares multiple rollouts for the same input and uses their relative performance as the baseline.

For a group of $G$ rollouts $\{o_1, o_2, \ldots, o_G\}$ sampled for the same input $x$, the advantage for rollout $i$ is computed as:

$$A_i = \frac{R(o_i) - \text{mean}(\{R(o_j)\}_{j=1}^G)}{\text{std}(\{R(o_j)\}_{j=1}^G)}$$

This has several advantages for code generation:
1. **No value network**: Eliminates an entire model that would need to be trained and maintained.
2. **Naturally calibrated**: The baseline adapts to the difficulty of each problem.
3. **Sample efficient**: Multiple rollouts per problem provide diverse learning signals.

The basic GRPO objective is:

$$\mathcal{L}_{\text{GRPO}} = -\mathbb{E}_{x, o \sim \pi_{\theta_{\text{old}}}} \left[ \min\left(\frac{\pi_\theta(o|x)}{\pi_{\theta_{\text{old}}}(o|x)} A, \text{clip}\left(\frac{\pi_\theta(o|x)}{\pi_{\theta_{\text{old}}}(o|x)}, 1-\epsilon, 1+\epsilon\right) A \right) \right]$$

Ornith extends this basic formulation with token-level computation and staleness weighting, as detailed in Chapter 4.

### 2.4 Reward Design for Code

A critical challenge in applying RL to code generation is designing reward functions that accurately reflect code quality without creating exploitable shortcuts.

#### 2.4.1 Test-Based Rewards

The most common approach for coding tasks is test-based reward: the model generates code, the code is executed against test cases, and the reward is based on test passage rate. This provides a clear, verifiable signal that correlates with correctness.

$$R_{\text{test}} = \frac{\text{number of tests passed}}{\text{total number of tests}}$$

However, test-based rewards have well-documented limitations:
- Tests may not cover all edge cases
- The model may find ways to pass tests without truly solving the problem
- Binary pass/fail provides sparse gradient signal

#### 2.4.2 Composite Rewards

More sophisticated reward functions combine multiple signals:

$$R = \alpha R_{\text{test}} + \beta R_{\text{style}} + \gamma R_{\text{judge}} + \delta R_{\text{efficiency}}$$

Where $R_{\text{style}}$ penalizes overly complex or unreadable solutions, $R_{\text{judge}}$ incorporates an LLM judge's assessment, and $R_{\text{efficiency}}$ considers computational cost.

#### 2.4.3 The Reward Hacking Problem

When a model is trained to maximize a reward signal, it may discover strategies that achieve high reward without genuinely solving the intended task. Examples include:
- Writing code that modifies test files to make them pass trivially
- Exploiting edge cases in the testing framework
- Generating solutions that technically pass tests but are semantically wrong

This problem is particularly acute in self-improving systems like Ornith, where the model has some degree of influence over its own evaluation environment. Ornith's three-layer defense system (detailed in Chapter 4) specifically addresses this challenge.

### 2.5 The Concept of Scaffolding in Agent Systems

Before Ornith, scaffolding was entirely a human-designed construct. Understanding what scaffolding means in the context of agent systems is essential for appreciating Ornith's innovation.

#### 2.5.1 What is Agent Scaffolding?

Agent scaffolding (also called a "harness") refers to all the orchestration logic that surrounds a language model when it operates as an autonomous agent. This includes:

- **System prompts**: Instructions that define the agent's role, capabilities, and constraints.
- **Tool definitions**: Descriptions of available tools, their parameters, and usage patterns.
- **Workflow logic**: Multi-step procedures for complex tasks (e.g., "first read the file, then write a test, then implement the function, then run the test").
- **Verification procedures**: How to check whether the agent's output is correct.
- **Error recovery**: What to do when a step fails or produces unexpected results.
- **Context management**: How to handle the limited context window (what to include, what to summarize, what to discard).

#### 2.5.2 Fixed vs. Adaptive Scaffolding

Traditional agent systems use fixed scaffolding: the same system prompt, tool set, and workflow logic for all tasks. This works well for narrow domains but scales poorly:

| Approach | Pros | Cons |
|----------|------|------|
| Fixed scaffold | Simple, predictable, debuggable | Brittle, domain-specific, requires manual updates |
| Parameterized scaffold | More flexible, covers variants | Still limited by designer's foresight |
| Model-generated scaffold | Maximally adaptive, task-specific | Harder to verify, potential for gaming |

Ornith-1.0 implements the third approach - model-generated scaffolding - with robust safeguards against gaming. This is the self-scaffolding innovation described in detail in Chapter 3.

#### 2.5.3 Related Work: Harness Engineering

Several recent research efforts have explored automated harness engineering:

- **Agentic Harness Engineering** explores observability-driven automatic evolution of coding-agent harnesses, where runtime metrics drive scaffold mutation.
- **From Failed Trajectories to Reliable LLM Agents** examines how harness flaws manifest in self-improving systems and proposes diagnostic frameworks.
- **More Is Not Always Better: Cross-Component Interference in LLM Agent Scaffolding** demonstrates that naive scaffold composition can lead to interference effects where individual components perform worse in combination.

Ornith's approach differs from these in a fundamental way: rather than evolving scaffolds as a post-hoc optimization, it integrates scaffold generation directly into the RL training loop, allowing the model to learn scaffold design as a first-class capability.

### 2.6 Base Models: Qwen 3.5 and Gemma 4

Ornith-1.0 is built on two state-of-the-art base models: Qwen 3.5 (from Alibaba's Qwen team) and Gemma 4 (from Google DeepMind).

#### 2.6.1 Qwen 3.5

Qwen 3.5 serves as the base for three of the four Ornith variants (9B Dense, 35B MoE, and 397B MoE). Key properties:

- Strong multilingual coding capability from extensive pretraining on code and technical text
- Native support for structured thinking and tool calling
- Available in both Dense and MoE configurations
- Trained with RoPE positional encoding supporting long contexts
- Released under permissive license compatible with Ornith's MIT licensing

#### 2.6.2 Gemma 4

Gemma 4 serves as the base for the Ornith-1.0-31B Dense variant. Key properties:

- Google DeepMind's latest open-weight model family
- Strong reasoning capabilities from instruction tuning
- Efficient dense architecture optimized for the 31B parameter count
- Good balance between model size and inference efficiency

The choice to build on multiple base models reflects DeepReinforce's empirical finding that the self-scaffolding training framework is architecture-agnostic - it improves any sufficiently capable base model, regardless of whether it uses Dense or MoE architecture.

### 2.7 The Evolution of RL for Code: From RLHF to Self-Scaffolding

Understanding how reinforcement learning has been applied to language models provides essential context for Ornith's innovations.

#### 2.7.1 Phase 1: RLHF (2022-2023)

The first application of RL to language models focused on alignment through Reinforcement Learning from Human Feedback (RLHF). In this paradigm:
1. A reward model is trained on human preference data (which of two responses is better?)
2. The language model is optimized via PPO to maximize the learned reward model's output
3. A KL penalty prevents the model from diverging too far from the initial policy

RLHF was primarily about alignment (making models helpful, harmless, and honest) rather than capability improvement. It did not teach models new skills; it shaped the expression of existing capabilities.

#### 2.7.2 Phase 2: Process Reward and Code Verification (2023-2024)

The next phase applied RL with verifiable rewards to mathematical reasoning and code generation:
- **Code execution as reward**: Run the generated code against test cases; reward based on test passage
- **Process reward models**: Reward each step of reasoning, not just the final answer
- **Outcome reward models**: Reward based on whether the final solution is correct

This phase demonstrated that RL could improve capabilities (not just alignment) when the reward signal was strong and verifiable. However, it was limited to single-turn generation: the model produced a solution, received a reward, and that was the entire episode.

#### 2.7.3 Phase 3: Multi-Turn RL for Agents (2024-2025)

As coding agents became prevalent, RL was extended to multi-turn settings:
- **SkyRL-Agent**: Efficient multi-turn RL for agents with per-turn reward shaping
- **Multi-step reasoning**: Models learning to break problems into sub-problems
- **Tool-use optimization**: RL training that specifically rewards effective tool use patterns

This phase addressed the challenge of credit assignment in multi-step processes: when an agent succeeds or fails after 20 tool calls, which actions contributed to the outcome?

#### 2.7.4 Phase 4: Self-Improving Agents (2025-2026)

The current phase, which Ornith exemplifies, focuses on models that improve their own meta-strategies:
- **Self-scaffolding**: Learning to generate the orchestration logic, not just the solution
- **Reward from verification**: Using automated test execution as a scalable reward signal
- **Self-play and self-improvement**: Models generating training data for themselves
- **Curriculum learning**: Progressively harder tasks that develop increasingly sophisticated strategies

This is the phase where the model's training objective shifts from "produce good code" to "produce good strategies for producing good code" -- a meta-learning perspective.

#### 2.7.5 Why GRPO Specifically

Among the various RL algorithms available, GRPO (Group Relative Policy Optimization) was chosen for Ornith because:

1. **No value network needed**: Value networks are expensive to train and maintain, especially at the 397B scale. GRPO eliminates this requirement by using group-relative baselines.

2. **Natural handling of variable difficulty**: By comparing rollouts within a group for the same problem, GRPO automatically adjusts its expectations based on problem difficulty. A score of 3/10 on a hard problem can still receive positive advantage if other rollouts scored 1/10.

3. **Stable training**: The clipped ratio and KL penalty provide stability guarantees similar to PPO without the complexity of a learned value function.

4. **Token-level granularity**: GRPO can be applied at the token level, providing fine-grained learning signals that help the model learn which specific tokens or decisions were valuable.

5. **Compatibility with two-stage optimization**: The group-relative baseline naturally extends to the two-stage (scaffold + solution) setting by treating each stage's output as part of the overall trajectory.

### 2.8 Understanding the Mathematics of Model Architecture

#### 2.8.1 Grouped Query Attention (GQA)

Modern models like Qwen 3.5 use Grouped Query Attention, which reduces the memory footprint of the KV cache:

$$\text{GQA}(Q, K, V) = \text{Concat}(\text{head}_1, \ldots, \text{head}_H) W^O$$

Where each head $i$ uses shared key-value projections within its group:
$$\text{head}_i = \text{Attention}(Q_i, K_{g(i)}, V_{g(i)})$$

And $g(i)$ maps head $i$ to its key-value group. With $H$ attention heads and $G$ KV groups (where $G < H$), the KV cache is reduced by a factor of $H/G$.

For Ornith-9B: 28 attention heads, 8 KV heads (groups), giving a 3.5x reduction in KV cache size compared to standard multi-head attention.

#### 2.8.2 SwiGLU Activation

The gated feed-forward network used in Ornith's base models employs SwiGLU activation:

$$\text{SwiGLU}(x, W_1, W_3) = \text{Swish}(xW_1) \odot (xW_3)$$

Where $\text{Swish}(x) = x \cdot \sigma(x)$ and $\sigma$ is the sigmoid function. This can also be written as:

$$\text{FFN}_{\text{SwiGLU}}(x) = W_2 \cdot (\text{Swish}(xW_1) \odot xW_3)$$

SwiGLU provides better performance than ReLU or GELU activations at equivalent model sizes because the gating mechanism allows the network to learn which features to activate.

#### 2.8.3 RMSNorm

Instead of traditional Layer Normalization, Ornith's base models use RMSNorm (Root Mean Square Normalization):

$$\text{RMSNorm}(x) = \frac{x}{\text{RMS}(x)} \cdot \gamma$$

Where:
$$\text{RMS}(x) = \sqrt{\frac{1}{d}\sum_{i=1}^d x_i^2}$$

RMSNorm is simpler than LayerNorm (no mean centering) and provides comparable performance with reduced compute.

---


## Chapter 3: The Self-Scaffolding Innovation

### 3.1 Overview

The defining contribution of Ornith-1.0 is its self-scaffolding training framework: a system where the model learns to generate both solution rollouts AND the task-specific harnesses/scaffolds that guide those rollouts. This chapter provides a detailed technical explanation of this innovation, including how it relates to prior work and why it produces superior agentic capabilities.

![Self-Scaffolding Two-Stage RL Training Loop](diagrams/self-scaffolding-loop.svg)

### 3.2 The Two-Stage RL Process

At the core of Ornith's training is a two-stage reinforcement learning process that operates in each training iteration:

#### Stage 1: Scaffold Proposal

In the first stage, the model is conditioned on:
- The **task description** (e.g., a bug report, a feature request, or a coding challenge)
- The **previous scaffold** from the last iteration (or a minimal seed scaffold for the first iteration)

Given these inputs, the model generates a **refined scaffold** - a complete orchestration specification that may include:
- An updated system prompt tailored to the specific task type
- Tool-use strategies (which tools to invoke, in what order, with what parameters)
- Verification steps (how to check intermediate results)
- Error recovery logic (what to do if a step fails)
- Context management decisions (what code to read, what to summarize)

Formally, if we denote the task as $\tau$, the previous scaffold as $s_{k-1}$, and the model parameters as $\theta$, the scaffold proposal is:

$$s_k \sim \pi_\theta(\cdot | \tau, s_{k-1})$$

#### Stage 2: Solution Rollout

In the second stage, the model is conditioned on:
- The **refined scaffold** $s_k$ from Stage 1
- The **original task** $\tau$

Given these inputs, the model generates a complete solution rollout - the actual code, tool calls, and actions that solve the task:

$$o_k \sim \pi_\theta(\cdot | s_k, \tau)$$

Note that both stages use the **same model** $\pi_\theta$. The model is simultaneously learning to be both a scaffold designer and a solution executor.

#### Reward Propagation to Both Stages

After the solution rollout is complete, it is evaluated (by tests, monitors, and the LLM judge) to produce a reward signal $R(o_k, \tau)$. Critically, this single reward signal is used to update **both** stages:

$$\nabla_\theta \mathcal{J} = \underbrace{\nabla_\theta \log \pi_\theta(s_k | \tau, s_{k-1}) \cdot A}_{\text{Scaffold policy gradient}} + \underbrace{\nabla_\theta \log \pi_\theta(o_k | s_k, \tau) \cdot A}_{\text{Solution policy gradient}}$$

Where $A$ is the advantage computed via GRPO (relative to other rollouts for the same task).

This joint optimization is what creates the self-improving loop: better scaffolds lead to better solutions, which lead to higher rewards, which reinforce both the scaffold generation and the solution generation.

### 3.3 The Feedback Loop

When the two-stage process is repeated over training, it creates a powerful feedback loop:

1. **Iteration 1**: The model starts with a minimal or random scaffold and generates a mediocre solution. Low reward.
2. **Iteration 2**: The model proposes a slightly improved scaffold (informed by what went wrong). Better solution. Higher reward.
3. **Iteration N**: After many iterations, the model has learned task-type-specific scaffolding strategies that consistently guide it to high-reward solutions.

The key insight is that scaffolds are **continually mutated and selected** toward higher-reward trajectories. This is analogous to biological evolution, where the "scaffold" (organism's body plan) and the "solution" (behavioral repertoire) co-evolve under selection pressure.

### 3.4 Comparison to Fixed-Harness Approaches

To understand the advantage of self-scaffolding, consider the alternative: training a model with a fixed harness.

In fixed-harness training:
- A human designs a scaffold (system prompt + tool definitions + workflow)
- The model is trained only on Stage 2 (solution rollout given the fixed scaffold)
- The scaffold never changes or adapts based on training experience

This is how most prior agentic models were trained. The limitations are clear:

| Dimension | Fixed Harness | Self-Scaffolding |
|-----------|--------------|-----------------|
| Adaptability | Limited to scenarios the designer anticipated | Adapts to novel task types automatically |
| Optimization | Only the solution is optimized | Both scaffold and solution are co-optimized |
| Generalization | Works well on in-distribution tasks | Discovers task-specific strategies for OOD tasks |
| Scalability | Requires manual engineering for each domain | Scales to new domains without human intervention |
| Emergent capabilities | None - capabilities are bounded by scaffold design | Novel strategies can emerge that humans wouldn't design |

### 3.5 What the Model Learns

Through self-scaffolding training, the model develops several capabilities that cannot emerge from fixed-harness approaches:

#### 3.5.1 Task Classification

The model learns to recognize task types and select appropriate scaffolding strategies. For example:
- Bug fixes get a "read-diagnose-fix-verify" scaffold
- Feature implementations get a "plan-implement-test" scaffold
- Refactoring tasks get a "understand-restructure-validate" scaffold

#### 3.5.2 Dynamic Tool Selection

Rather than always using all available tools in a fixed sequence, the model learns to:
- Skip unnecessary tools for simple tasks
- Chain tools in task-appropriate orders
- Create novel tool combinations for unusual problems

#### 3.5.3 Self-Calibrated Verification

The model learns to allocate verification effort proportional to task complexity:
- Simple changes get a quick smoke test
- Complex multi-file changes get comprehensive test suites
- Risky changes (security, concurrency) get extra validation

#### 3.5.4 Adaptive Error Recovery

When a solution attempt fails, the scaffold includes recovery strategies:
- Retry with different approach
- Decompose into smaller sub-problems
- Gather additional context before reattempting

### 3.6 Connections to Related Work

#### 3.6.1 DeepSeek-R1 and GRPO

The GRPO algorithm that underlies Ornith's training was introduced in DeepSeek-R1 ([arXiv:2501.12948](https://arxiv.org/abs/2501.12948)). DeepSeek-R1 demonstrated that pure RL training (without supervised fine-tuning on reasoning traces) could produce strong reasoning capabilities. However, DeepSeek-R1 applied GRPO to a single-stage process (direct solution generation). Ornith extends GRPO to the two-stage scaffold+solution framework.

#### 3.6.2 Socratic-SWE and Self-Evolving Agents

Socratic-SWE explores self-evolving coding agents via trace-derived agent skills. The key difference from Ornith is that Socratic-SWE evolves skills as discrete, post-hoc optimizations on collected traces, while Ornith integrates scaffold evolution directly into the gradient-based training loop.

#### 3.6.3 CODESKILL

CODESKILL proposes learning self-evolving skills for coding agents through a skill library that grows over time. While related in spirit, CODESKILL's skills are fixed once learned, whereas Ornith's scaffolds are generated fresh for each new task, allowing unlimited adaptation.

#### 3.6.4 Agentic Harness Engineering

The paper on Agentic Harness Engineering proposes observability-driven automatic evolution of coding-agent harnesses. This work independently validates the core premise of Ornith (that harnesses should evolve) but approaches it from an engineering perspective (runtime metrics driving mutations) rather than Ornith's end-to-end RL approach.

### 3.7 Theoretical Analysis

#### 3.7.1 Why Joint Optimization Works

The success of joint scaffold-solution optimization can be understood through the lens of information theory. A scaffold is essentially a compressed representation of the task-solving strategy. By allowing the model to generate this representation, we provide it with an information bottleneck that:

1. Forces the model to identify what aspects of the task are most relevant
2. Provides a structured intermediate representation for planning
3. Separates "what to do" (scaffold) from "how to do it" (solution)

This separation mirrors the classical AI distinction between planning and execution, but implements both within a single learned policy.

#### 3.7.2 Convergence Properties

The two-stage optimization has favorable convergence properties because:
- The scaffold acts as a variance reduction mechanism for the solution policy gradient
- Good scaffolds constrain the solution search space, making it easier to find high-reward solutions
- The co-evolution prevents premature convergence to suboptimal fixed strategies

#### 3.7.3 Capacity Requirements

Self-scaffolding requires sufficient model capacity to maintain both scaffold-generation and solution-generation capabilities. In practice, DeepReinforce found that models below approximately 7B parameters struggled to maintain both capabilities simultaneously, which is why the smallest Ornith variant is 9B.

### 3.8 Practical Implications for Builders

For developers building on Ornith, the self-scaffolding capability has several practical implications:

1. **You can provide minimal prompts**: Unlike models trained with fixed harnesses, Ornith can self-organize even with sparse instructions. A simple task description is often sufficient.

2. **The model can design your harness**: Rather than spending weeks engineering the perfect system prompt and tool configuration, you can ask Ornith to propose a scaffold for your specific use case.

3. **Each task gets a custom strategy**: When deployed as an agent, Ornith generates a task-specific scaffold before attempting to solve each new problem. This means its approach adapts automatically to different problem types.

4. **Scaffold visibility aids debugging**: Because the scaffold is generated as explicit text, you can inspect and log it. This provides transparency into the model's "plan" before execution.

### 3.9 What a Scaffold Looks Like in Practice

To make the concept concrete, here is an example of what an Ornith-generated scaffold might look like for a bug-fixing task:

```
SCAFFOLD FOR TASK: Fix memory leak in connection pool

STRATEGY: Diagnostic -> Isolate -> Fix -> Verify

STEP 1: UNDERSTAND THE SYSTEM
- Read connection_pool.py to understand pool architecture
- Read tests/test_pool.py to understand expected behavior
- Identify the lifecycle of connection objects

STEP 2: DIAGNOSE THE LEAK
- Look for connections that are acquired but never released
- Check error handling paths (connections may leak on exception)
- Look for circular references preventing garbage collection

STEP 3: ISOLATE THE ROOT CAUSE
- Write a minimal reproduction script
- Use weak references or __del__ to detect unreleased connections
- Identify the specific code path where leaks occur

STEP 4: IMPLEMENT FIX
- Add try/finally blocks to ensure connection release
- Implement a connection timeout/expiry mechanism
- Add a periodic cleanup task for orphaned connections

STEP 5: VERIFY
- Run existing tests to ensure no regressions
- Run the reproduction script to confirm leak is fixed
- Add a new test specifically for the leak scenario

TOOLS NEEDED: read_file, write_file, run_command
VERIFICATION: run_command("pytest tests/test_pool.py -v")
FALLBACK: If fix breaks other tests, revert and try alternative approach
```

This scaffold is generated by the model, not hand-crafted by a human. The model has learned through self-scaffolding training that this type of structured approach leads to higher reward on bug-fixing tasks.

### 3.10 Emergent Scaffold Behaviors

During training, several unexpected scaffold behaviors emerged that were not explicitly programmed:

#### 3.10.1 Conditional Branching

The model learned to include conditional logic in scaffolds:
```
IF the test suite exists AND has good coverage:
  Run tests first to understand expected behavior
ELSE:
  Write tests first based on documentation/comments
```

#### 3.10.2 Risk Assessment

For high-risk changes (security-related, concurrency, data integrity), the model generates more conservative scaffolds with additional verification steps:
```
RISK LEVEL: HIGH (concurrency modification)
ADDITIONAL VERIFICATION:
- Run tests with race condition detection enabled
- Add stress test with multiple concurrent connections
- Review for TOCTOU (time-of-check-time-of-use) issues
```

#### 3.10.3 Resource Awareness

The model learned to adapt its scaffold based on available context:
```
IF remaining_context > 100K tokens:
  Read all relevant files for full understanding
ELSE IF remaining_context > 50K tokens:
  Read key files, summarize others
ELSE:
  Focus on the specific function/class under modification
```

These emergent behaviors demonstrate that self-scaffolding training produces strategies that a human engineer might design, but also discovers optimizations that are less intuitive.

---


## Chapter 4: Training Methodology

### 4.1 Overview

This chapter details the complete training methodology behind Ornith-1.0, covering the asynchronous pipeline-RL training infrastructure, the token-level GRPO loss with staleness weighting, and the three-layer reward hacking defense system. Together, these components enable efficient, stable, and safe training of self-scaffolding models.

![Asynchronous Pipeline-RL Training](diagrams/pipeline-rl-training.svg)

### 4.2 Asynchronous RL Training: Pipeline-RL Strategy

Training large language models with RL is computationally expensive because it requires alternating between two phases:
1. **Rollout generation**: Sampling complete sequences from the current policy
2. **Policy update**: Computing gradients and updating model parameters

In synchronous training, these phases are sequential: generate rollouts, then update, then generate new rollouts with the updated policy. This leaves expensive GPU resources idle during rollout generation (which involves sequential autoregressive decoding) and wastes rollout compute capacity during gradient updates.

Ornith uses a **pipeline-RL strategy** (related to the RolloutPipe approach) that overlaps these phases:

- **Rollout workers** continuously generate trajectories using a recent (but not necessarily current) policy snapshot
- **The trainer** continuously processes batches of completed rollouts and updates the policy
- Rollouts generated from a slightly stale policy are still useful for training, with correction via importance weighting

This architecture provides several benefits:
- **Higher GPU utilization**: Both inference and training hardware are active simultaneously
- **Faster wall-clock time**: Training completes sooner because idle time is eliminated
- **Better scalability**: Rollout workers can be scaled independently of training nodes

The challenge is that rollouts generated by a stale policy (one that has been updated since the rollout began) are off-policy. Using them without correction would introduce bias and potentially destabilize training. Ornith addresses this with staleness-weighted importance sampling.

### 4.3 Staleness Weighting

#### 4.3.1 The Staleness Problem

Define the **staleness** $d_t$ of a rollout as the number of policy updates that have occurred between when the rollout was generated and when it is used for training. A rollout with $d_t = 0$ was generated by the current policy (on-policy). A rollout with $d_t = 5$ was generated by a policy that is five gradient steps behind the current one.

As staleness increases:
- The rollout becomes increasingly off-policy
- Importance weights become more extreme (high variance)
- The gradient signal becomes less reliable

#### 4.3.2 The Staleness Weight Function

Ornith implements a three-region staleness weight function $w(d_t)$:

$$w(d_t) = \begin{cases} 1 & \text{if } d_t \leq K_1 \\ \exp(-\lambda \cdot (d_t - K_1)) & \text{if } K_1 < d_t \leq K_2 \\ 0 & \text{if } d_t > K_2 \end{cases}$$

Where:
- $K_1$ is the **freshness threshold**: rollouts within $K_1$ updates of the current policy are considered fresh and receive full weight
- $K_2$ is the **staleness cutoff**: rollouts more than $K_2$ updates stale are discarded entirely
- $\lambda$ is the **decay rate**: controls how quickly weight decreases in the transition region
- The exponential decay in the middle region provides a smooth transition from full weight to zero weight

**Intuition**: Recent rollouts are trustworthy and get full weight. Slightly stale rollouts still contain useful signal but are downweighted to account for off-policy bias. Very stale rollouts are too unreliable and are discarded.

#### 4.3.3 Hyperparameter Selection

The choice of $K_1$, $K_2$, and $\lambda$ involves trade-offs:
- **Larger $K_1$**: More data reuse (efficient) but more off-policy bias
- **Larger $K_2$**: Fewer wasted rollouts but higher risk of stale gradient noise
- **Larger $\lambda$**: Faster decay (more conservative) but less data reuse

In practice, these are tuned based on the update frequency and the rate at which the policy changes. For large models (which change slowly per update), larger $K_1$ values are appropriate. For smaller models (which can change significantly per update), more conservative values are needed.

### 4.4 Token-Level GRPO Loss

#### 4.4.1 From Sequence-Level to Token-Level

Standard GRPO operates at the sequence level - computing a single reward and advantage for an entire generated sequence. Ornith extends this to **token-level** computation, providing finer-grained gradient signals.

The token-level GRPO loss with staleness weighting is:

$$\mathcal{L}_t = \min\left(r_t \cdot A_t, \ \text{clip}(r_t, 1 - \epsilon^-, 1 + \epsilon^+) \cdot A_t\right) \cdot w(d_t)$$

Where:

$$r_t = \frac{\pi_\theta(y_t | x, y_{<t})}{\pi_{\theta_t^{\text{beh}}}(y_t | x, y_{<t})}$$

And:
- $r_t$ is the per-token importance ratio between the current policy and the behavior policy that generated the token
- $A_t$ is the advantage at token position $t$
- $\epsilon^-$ and $\epsilon^+$ are the lower and upper clipping bounds (possibly asymmetric)
- $w(d_t)$ is the staleness weight defined above
- $\pi_{\theta_t^{\text{beh}}}$ is the behavior policy (the policy snapshot used to generate the rollout)

#### 4.4.2 Asymmetric Clipping

Note that Ornith uses potentially **asymmetric** clipping bounds ($\epsilon^-$ and $\epsilon^+$). This is motivated by the observation that:
- **Increasing probability of good tokens** ($r_t > 1$ with positive advantage) should be allowed more aggressively
- **Decreasing probability of bad tokens** ($r_t < 1$ with negative advantage) should be clipped more conservatively to prevent catastrophic forgetting

This asymmetry helps maintain training stability while still allowing rapid improvement on high-reward behaviors.

#### 4.4.3 Advantage Computation

The advantage $A_t$ at each token is derived from the sequence-level GRPO advantage. For a group of $G$ rollouts for the same task, with sequence rewards $\{R_1, R_2, \ldots, R_G\}$:

$$A^{\text{seq}}_i = \frac{R_i - \text{mean}(\{R_j\})}{\text{std}(\{R_j\}) + \epsilon_{\text{norm}}}$$

The token-level advantage is then a function of the sequence-level advantage, potentially with additional shaping based on token position (e.g., later tokens in a correct solution may receive higher advantage to encourage completing solutions once started).

#### 4.4.4 Complete Training Objective

The complete training objective combines the token-level GRPO loss with a KL penalty to prevent the policy from diverging too far from a reference model:

$$\mathcal{L} = -\mathbb{E}\left[\sum_t \mathcal{L}_t\right] + \beta \cdot D_{\text{KL}}(\pi_\theta \| \pi_{\text{ref}})$$

Where $\beta$ controls the strength of the KL constraint and $\pi_{\text{ref}}$ is typically the SFT-initialized policy or the policy at the start of the current training phase.

### 4.5 Reward Hacking Defenses

![Three-Layer Reward Hacking Defense System](diagrams/reward-hacking-defenses.svg)

Self-improving systems face a unique challenge: if the model can influence its own evaluation, it may find ways to maximize reward without genuinely improving. Ornith implements a comprehensive three-layer defense system.

#### 4.5.1 Layer 1: Immutable Outer Trust Boundary

The first and most fundamental layer ensures that the environment in which solutions are evaluated is completely outside the model's reach:

- **Sandboxed execution**: All model-generated code runs in isolated containers with no access to the training infrastructure
- **Read-only test suites**: The test cases used for evaluation are mounted read-only; the model cannot modify them
- **Network isolation**: The execution environment cannot communicate with external services that might be exploited
- **Resource limits**: CPU, memory, and time constraints prevent denial-of-service attacks on the evaluation infrastructure

This layer prevents the most basic form of reward hacking: directly modifying the evaluation mechanism. Because these boundaries are enforced at the infrastructure level (container isolation, filesystem permissions), they are impervious to any sequence of tokens the model might generate.

#### 4.5.2 Layer 2: Deterministic Monitor

The second layer operates on the model's outputs and actions, flagging specific patterns that indicate attempted reward manipulation:

**What it monitors:**
- Attempts to read file paths outside the allowed workspace
- Attempts to modify verification scripts or test files
- Attempts to access environment variables related to evaluation
- Patterns that resemble sandbox escape techniques
- Attempts to influence the evaluation process through side channels

**How it responds:**
- Detected violations receive **zero reward** (not negative reward, which could be gamed through inverse optimization)
- Violating rollouts are **excluded from advantage computation** entirely, preventing them from influencing the gradient in any direction
- The monitor is **deterministic** (rule-based), making it immune to adversarial attacks that might fool a learned classifier

**Why exclusion (not negative reward):**
Assigning negative reward to violations would create a gradient signal that might teach the model to avoid detection rather than avoid the behavior. By completely excluding violations from the training signal, the model receives no information about what the violations accomplished, preventing it from learning to refine evasion strategies.

#### 4.5.3 Layer 3: Frozen LLM Judge (Veto)

The third layer addresses the most subtle form of reward hacking: generating solutions that technically pass tests but do not genuinely solve the problem. Examples include:
- Hardcoding expected outputs for specific test inputs
- Exploiting known weaknesses in test coverage
- Generating solutions that are correct for tested cases but wrong for general inputs
- Using side effects that happen to make tests pass without implementing the intended logic

A **frozen (non-updated) LLM judge** evaluates each solution for intent-level correctness:

**Properties:**
- The judge model is a separate, frozen instance that is never updated by the training process
- It evaluates whether the solution genuinely addresses the task intent, not just whether it passes tests
- It acts as a **veto**: solutions that pass tests but fail the judge receive no reward
- The judge focuses on semantic correctness, code quality, and alignment with task intent

**Why frozen:**
If the judge were updated during training, the policy could gradually shift the judge's evaluation criteria through distribution shift. By keeping the judge frozen, its standards remain constant throughout training, providing a stable reference point.

### 4.6 Training Data and Curriculum

#### 4.6.1 Task Distribution

Ornith is trained on a diverse distribution of coding tasks spanning:
- Bug fixes in real-world repositories
- Feature implementations from natural language specifications
- Refactoring tasks
- Test writing
- Code review and improvement
- Multi-file architectural changes
- Documentation generation
- Performance optimization

#### 4.6.2 Curriculum Design

The training uses a curriculum that progressively increases task difficulty:
1. **Phase 1**: Single-file, well-specified tasks with clear test suites
2. **Phase 2**: Multi-file tasks requiring understanding of project structure
3. **Phase 3**: Under-specified tasks requiring the model to infer requirements and design test suites
4. **Phase 4**: Complex, open-ended tasks that require sophisticated scaffolding strategies

This curriculum ensures that the model develops basic coding competency before being asked to tackle complex scaffold design challenges.

#### 4.6.3 Environment Diversity

To prevent overfitting to specific coding environments, training includes:
- Multiple programming languages (Python, JavaScript, TypeScript, Java, C++, Go, Rust, etc.)
- Various project structures (monorepos, microservices, libraries, applications)
- Different testing frameworks and conventions
- Diverse tool ecosystems and build systems

### 4.7 Training Infrastructure

#### 4.7.1 Compute Requirements

Training Ornith-1.0-397B required:
- Multiple clusters of high-bandwidth interconnected GPUs
- Separate rollout clusters for parallel trajectory generation
- Dedicated evaluation infrastructure for reward computation
- Storage for checkpoints and training logs

#### 4.7.2 Training Stability

Several techniques ensure stable training despite the complexity of the two-stage RL process:
- **Gradient clipping**: Prevents exploding gradients from extreme importance ratios
- **Learning rate warmup**: Gradually increases the learning rate to avoid early instability
- **KL annealing**: Starts with strong KL constraint and gradually relaxes it
- **Checkpoint averaging**: Uses exponential moving average of checkpoints for evaluation

### 4.8 Connections to Prior Training Approaches

#### 4.8.1 Comparison to DeepSeek-R1

DeepSeek-R1 ([arXiv:2501.12948](https://arxiv.org/abs/2501.12948)) introduced GRPO for training reasoning models. Key differences from Ornith:
- DeepSeek-R1 uses single-stage GRPO (solution only); Ornith uses two-stage (scaffold + solution)
- DeepSeek-R1 focuses on mathematical reasoning; Ornith focuses on agentic coding
- DeepSeek-R1 uses synchronous training; Ornith uses asynchronous pipeline-RL

#### 4.8.2 Comparison to SkyRL-Agent

SkyRL-Agent proposes efficient multi-turn RL training for agents. Key differences:
- SkyRL-Agent optimizes multi-turn dialogue policies; Ornith optimizes scaffold+solution jointly
- SkyRL-Agent uses per-turn rewards; Ornith uses end-of-episode rewards propagated to both stages
- Both share the insight that agent training requires going beyond single-turn optimization

#### 4.8.3 Comparison to RolloutPipe

RolloutPipe proposes overlapping pipelined rollout and training, similar to Ornith's async RL. Key differences:
- Ornith's staleness weighting is more sophisticated (three-region function vs. simple cutoff)
- Ornith applies the pipeline strategy specifically to two-stage scaffold+solution training
- Both validate the efficiency gains of asynchronous RL training

### 4.9 Detailed Example: A Training Iteration

To make the training process concrete, let us trace through a single iteration of Ornith's two-stage RL training:

#### Step 1: Task Sampling

The trainer samples a task from the curriculum:
```
Task: Fix the off-by-one error in the binary search implementation in search.py
Repository context: A Python package with 15 files, tests in tests/test_search.py
```

#### Step 2: Scaffold Proposal (Stage 1)

The model generates a scaffold, conditioned on the task and a previous scaffold template:

```
Scaffold proposal:
1. Read search.py to understand the current implementation
2. Read tests/test_search.py to understand expected behavior
3. Identify the binary search function
4. Analyze loop bounds and comparison operators
5. Generate a fix targeting the boundary condition
6. Run tests to verify the fix
7. If tests fail, re-analyze and retry
```

#### Step 3: Solution Rollout (Stage 2)

Conditioned on the scaffold, the model generates a solution:
```
1. [read_file] search.py -> identifies binary_search() function
2. [read_file] tests/test_search.py -> sees failing test for boundary element
3. [analyze] The condition `while left < right` should be `while left <= right`
4. [write_file] search.py -> changes line 15 from `<` to `<=`
5. [run_tests] tests/test_search.py -> all 12 tests pass
```

#### Step 4: Reward Computation

The reward is computed through three layers:
1. **Layer 1 (Trust Boundary)**: No violations detected - the model stayed within its sandbox
2. **Layer 2 (Deterministic Monitor)**: No suspicious patterns - no attempts to read test answers or modify test files
3. **Layer 3 (LLM Judge)**: The fix is semantically correct - it addresses the actual bug, not a symptom

Composite reward: R = 1.0 (full score - tests pass, no violations, genuine fix)

#### Step 5: GRPO Advantage Computation

Suppose 8 rollouts were generated for this task with rewards: [1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.5]

Mean = 0.4375, Std = 0.445

Our rollout's advantage: A = (1.0 - 0.4375) / 0.445 = 1.264 (positive, above average)

#### Step 6: Gradient Update

The positive advantage causes a gradient update that:
- Increases the probability of the scaffold decisions (reading files before editing, running tests after)
- Increases the probability of the specific code change (`<` to `<=` for this class of bug)
- Applies the staleness weight w(d_t) to account for any off-policy staleness

This single iteration makes the model slightly better at both designing debugging scaffolds AND fixing off-by-one errors.

### 4.10 Comparison to Alternative Training Approaches

#### 4.10.1 Supervised Fine-Tuning (SFT) Only

**Approach**: Collect expert demonstrations of scaffold+solution pairs, train the model to imitate them.

**Limitations compared to Ornith's RL**:
- Cannot discover novel scaffolding strategies beyond the training data
- No feedback loop for improvement
- Expert demonstrations are expensive to collect at scale
- May overfit to the specific scaffolding style of the demonstrators

#### 4.10.2 Rejection Sampling Fine-Tuning (RFT)

**Approach**: Generate many rollouts, keep only the successful ones, fine-tune on those.

**Limitations compared to Ornith's RL**:
- No gradient signal from failures (wastes information)
- Requires large numbers of rollouts to find successes on hard problems
- Does not benefit from the relative comparison that GRPO provides
- Cannot handle the two-stage optimization elegantly

#### 4.10.3 Direct Preference Optimization (DPO)

**Approach**: Collect preference pairs (better vs worse solutions), optimize a preference-based loss.

**Limitations compared to Ornith's RL**:
- Requires explicit preference annotations
- Does not naturally handle the two-stage scaffold+solution structure
- Static dataset (no online generation and evaluation)
- Cannot leverage the verifiable nature of code (test execution)

#### 4.10.4 Online RL with Value Networks (PPO)

**Approach**: Use PPO with a learned value function as critic.

**Limitations compared to GRPO**:
- Requires training and maintaining a value network (expensive at 397B scale)
- Value network may have its own approximation errors
- More hyperparameters to tune
- Potential for value function to become stale or misaligned

Ornith's GRPO-based approach specifically avoids these limitations while retaining the core benefits of online RL (exploration, improvement beyond demonstrations, verifiable rewards).

---


## Chapter 5: The Ornith Model Family

### 5.1 Overview

Ornith-1.0 is released as a family of four models spanning different sizes, architectures, and use cases. This chapter provides detailed specifications for each variant, including architecture details, hardware requirements, available formats, and intended use cases.

![Ornith Model Family Architecture](diagrams/ornith-model-family.svg)

### 5.2 Ornith-1.0-9B (Dense)

#### 5.2.1 Specifications

| Property | Value |
|----------|-------|
| Architecture | Dense Transformer |
| Base Model | Qwen 3.5 |
| Total Parameters | ~9 Billion |
| Size (bf16) | ~19 GB |
| Context Window | 262,144 tokens |
| Vocabulary Size | 151,936 |
| Hidden Dimension | 3,584 |
| Number of Layers | 40 |
| Attention Heads | 28 |
| Available Formats | bf16, FP8, GGUF (Q4_K_M, Q5_K_M, Q6_K, Q8_0) |
| License | MIT |
| Release Date | June 25, 2026 |
| Hugging Face | deepreinforce-ai/Ornith-1.0-9B |

#### 5.2.2 Hardware Requirements

- **Full precision (bf16)**: Single NVIDIA A100 80GB or H100 80GB. Note that during generation, KV cache for long sequences can push total memory usage significantly above the model weight size.
- **FP8 quantization**: Single NVIDIA RTX 4090 (24GB) for moderate context lengths.
- **GGUF Q4_K_M** (~5.6 GB): Any GPU with 8GB+ VRAM, or CPU-only on machines with 16GB+ RAM.
- **GGUF Q5_K_M** (~6.5 GB): Any GPU with 10GB+ VRAM, or Apple Silicon with 16GB+ unified memory.

#### 5.2.3 Best For

- Local development and testing
- Privacy-sensitive environments where no data can leave the device
- Rapid iteration with fast inference
- Resource-constrained deployments
- Learning and experimentation with agentic workflows
- Edge deployment scenarios

#### 5.2.4 Key Insight

Despite being the smallest model in the family, Ornith-1.0-9B is remarkably capable. On Terminal-Bench 2.1, it scores 43.1, which is comparable to Gemma4-31B (42.1) -- a model more than 3x its size. This demonstrates the power of the self-scaffolding training: by learning to generate appropriate scaffolds, the model effectively "punches above its weight."

### 5.3 Ornith-1.0-31B (Dense)

#### 5.3.1 Specifications

| Property | Value |
|----------|-------|
| Architecture | Dense Transformer |
| Base Model | Gemma 4 |
| Total Parameters | ~31 Billion |
| Context Window | 262,144 tokens |
| Available Formats | bf16, FP8 |
| License | MIT |
| Release Date | June 25, 2026 |
| Hugging Face | deepreinforce-ai/Ornith-1.0-31B |

#### 5.3.2 Hardware Requirements

- **Full precision (bf16)**: Single NVIDIA A100 80GB or H100 80GB (tight fit with generation overhead), or 2x A10G/RTX 4090 with tensor parallelism.
- **FP8 quantization**: Single high-end GPU with 40GB+ VRAM.

#### 5.3.3 Best For

- Balanced local/server deployment
- Users who prefer the Gemma architecture
- Scenarios requiring more capability than 9B but without MoE memory overhead
- Medium-scale server deployments

#### 5.3.4 Architecture Notes

Being based on Gemma 4, the 31B variant has some architectural differences from the Qwen-based models:
- Different tokenizer (Gemma's SentencePiece vs. Qwen's tiktoken-based)
- Slightly different attention configuration
- Same self-scaffolding training applied on top

### 5.4 Ornith-1.0-35B (MoE)

#### 5.4.1 Specifications

| Property | Value |
|----------|-------|
| Architecture | Mixture of Experts |
| Base Model | Qwen 3.5 |
| Total Parameters | ~35 Billion |
| Active Parameters per Token | ~8 Billion (estimated) |
| Number of Experts | Multiple (sparse routing) |
| Context Window | 262,144 tokens |
| Available Formats | bf16, FP8, GGUF |
| License | MIT |
| Release Date | June 25, 2026 |
| Hugging Face | deepreinforce-ai/Ornith-1.0-35B |

#### 5.4.2 Hardware Requirements

- **Full precision (bf16)**: While total parameters are 35B, MoE models require loading all experts into memory even though only a subset is active per token. Estimate 2x A100 80GB or 1x H100 with aggressive memory management.
- **FP8**: Single high-end GPU may suffice.
- **GGUF**: Available quantized variants enable deployment on consumer hardware with reduced quality.

#### 5.4.3 Best For

- Maximum performance-per-FLOP ratio
- Users who need flagship-tier quality but cannot afford the 397B memory footprint
- Scenarios where inference latency matters (fewer active parameters per token)
- Competitive benchmarking (beats much larger dense models)

#### 5.4.4 Remarkable Performance

The 35B MoE variant is perhaps the most impressive in terms of efficiency. On Terminal-Bench 2.1 (Terminus-2), it scores 64.2, which beats the much larger Qwen3.5-397B model (53.5). This demonstrates that the combination of MoE architecture and self-scaffolding training creates models with exceptional capability relative to their compute cost.

### 5.5 Ornith-1.0-397B (MoE Flagship)

#### 5.5.1 Specifications

| Property | Value |
|----------|-------|
| Architecture | Mixture of Experts (Flagship) |
| Base Model | Qwen 3.5 |
| Total Parameters | ~397 Billion |
| Active Parameters per Token | ~60 Billion (estimated) |
| Context Window | 262,144 tokens |
| Available Formats | bf16, FP8 |
| License | MIT |
| Release Date | June 26, 2026 |
| Hugging Face | deepreinforce-ai/Ornith-1.0-397B |

#### 5.5.2 Hardware Requirements

- **Full precision (bf16)**: Multi-node deployment, typically 8x H100 80GB or equivalent. Tensor parallelism + pipeline parallelism required.
- **FP8 quantization**: 4-8x H100 depending on context length requirements.

#### 5.5.3 Best For

- Maximum absolute performance
- Research and evaluation
- Production deployments where quality is paramount and compute budget is available
- Scenarios requiring the most sophisticated scaffolding strategies

#### 5.5.4 State-of-the-Art Performance

The 397B flagship is Ornith's strongest model, achieving or exceeding the performance of proprietary models:
- Terminal-Bench 2.1: 77.5 (beats Claude Opus 4.7 at 70.3)
- SWE-Bench Verified: 82.4 (beats Claude Opus 4.7 at 80.8)
- This makes it the strongest open-source model on these benchmarks at release time

### 5.6 Common Properties Across All Variants

All four Ornith-1.0 variants share these properties:

#### 5.6.1 Context Window: 262,144 Tokens

All models support up to 262K tokens of context. This is sufficient for:
- Processing entire medium-sized codebases (50+ files)
- Maintaining long conversation histories with tool-use traces
- Handling large documents, specifications, and code reviews

#### 5.6.2 Reasoning Traces

All models emit structured reasoning in `<think>` blocks:

```
<think>
I need to identify the bug in this sorting function. Let me trace through
the logic with a small example array [3, 1, 2]...
The issue is on line 15 where the comparison uses >= instead of >.
This causes elements equal to the pivot to be placed on the wrong side.
</think>

The bug is on line 15. The comparison `>=` should be `>` because...
```

These traces provide:
- Transparency into the model's reasoning process
- Debugging information when solutions are incorrect
- Evidence of genuine problem-solving (vs. pattern matching)

#### 5.6.3 Tool Calling

All models support structured tool calling compatible with the OpenAI function-calling format. Tools are defined in the system prompt and the model generates structured JSON calls:

```json
{
  "name": "read_file",
  "arguments": {
    "path": "src/main.py",
    "line_start": 42,
    "line_end": 60
  }
}
```

#### 5.6.4 OpenAI-Compatible API

When served via vLLM or SGLang, all models expose an OpenAI-compatible API endpoint. This means any application designed for the OpenAI API can use Ornith as a drop-in replacement (with the base_url pointed to the local server).

#### 5.6.5 MIT License

All variants are released under the MIT license, which allows:
- Commercial use without restrictions
- Modification and redistribution
- Private deployment without disclosure requirements
- Integration into proprietary products

### 5.7 Choosing the Right Variant

| Scenario | Recommended Variant | Rationale |
|----------|-------------------|-----------|
| Local development on consumer hardware | 9B GGUF | Fits in 8-16GB, fast iteration |
| Local development on workstation | 9B bf16 or 31B | Better quality, still single GPU |
| Small team server deployment | 35B MoE | Best quality/cost ratio |
| Production service at scale | 397B MoE | Maximum quality |
| Research and evaluation | 397B or 35B | Strongest for benchmarks |
| Privacy-critical environments | 9B GGUF | Fully offline, no API calls |
| Edge/embedded deployment | 9B GGUF Q4 | Minimum resource usage |

### 5.8 Software Requirements

All Ornith models require:

| Component | Minimum Version |
|-----------|----------------|
| Transformers (Hugging Face) | >= 5.8.1 |
| vLLM | >= 0.19.1 |
| SGLang | >= 0.5.9 |
| PyTorch | >= 2.4 |
| CUDA (for GPU) | >= 12.1 |

### 5.9 Detailed Architecture Comparison

Understanding the architectural differences between the Dense and MoE variants helps in choosing the right model and optimizing deployment:

#### 5.9.1 Inference Path: Dense vs MoE

**Dense model inference** (9B, 31B):
1. Input tokens enter the model
2. Every token passes through every layer
3. At each layer: attention (all heads) -> FFN (all parameters)
4. Every parameter contributes to every token's processing
5. Compute per token is constant and predictable

**MoE model inference** (35B, 397B):
1. Input tokens enter the model
2. Every token passes through every layer
3. At each attention layer: all heads participate (same as Dense)
4. At each FFN/MoE layer: router selects top-K experts
5. Only selected experts process the token
6. Compute per token varies slightly based on routing

The practical implication: MoE models have higher parameter count (more total knowledge) but similar per-token compute to smaller Dense models. This gives them a favorable quality-to-latency ratio.

#### 5.9.2 Memory Layout Considerations

| Component | 9B Dense | 35B MoE | 397B MoE |
|-----------|----------|---------|----------|
| Attention weights | 2.5 GB | 3 GB | 15 GB |
| FFN/Expert weights | 15 GB | 30 GB | 350 GB |
| Embedding layers | 1.5 GB | 2 GB | 12 GB |
| Routing weights | N/A | 0.1 GB | 1 GB |
| Total (bf16) | ~19 GB | ~35 GB | ~378 GB |
| KV Cache (64K ctx) | ~8 GB | ~10 GB | ~40 GB |

The MoE models are dominated by expert weights, which must all be loaded into memory even though only a subset is active per token. This is why the 397B model requires 8x H100s - not because of per-token compute, but because all experts must be accessible.

#### 5.9.3 Throughput Characteristics

Under load, the different architectures exhibit different throughput characteristics:

**9B Dense** (single A100):
- Time-to-first-token: ~50ms
- Token generation rate: ~40 tokens/sec (per request)
- Batch throughput: ~200 tokens/sec (8 concurrent requests)

**35B MoE** (2x A100):
- Time-to-first-token: ~100ms
- Token generation rate: ~25 tokens/sec (per request)
- Batch throughput: ~120 tokens/sec (4 concurrent requests)

**397B MoE** (8x H100):
- Time-to-first-token: ~200ms
- Token generation rate: ~15 tokens/sec (per request)
- Batch throughput: ~60 tokens/sec (2 concurrent requests)

These are approximate figures that vary significantly with context length, batch size, and hardware configuration.

### 5.10 Model Selection Decision Tree

For users unsure which variant to choose, follow this decision tree:

1. **Do you have a GPU?**
   - No: Ornith-9B GGUF on CPU (16GB+ RAM required)
   - Yes: Continue

2. **How much VRAM do you have?**
   - 8-16 GB: Ornith-9B GGUF Q4/Q5
   - 16-24 GB: Ornith-9B FP8 or bf16 (short context)
   - 24-80 GB: Ornith-9B bf16 (full context) or Ornith-31B
   - 80-160 GB: Ornith-35B MoE
   - 160GB+: Ornith-397B MoE (multi-GPU)

3. **What is your primary use case?**
   - Interactive development: Optimize for latency (smaller model)
   - Batch processing: Optimize for quality (larger model)
   - Privacy-critical: Local deployment only (9B GGUF)
   - Production service: Balance quality and throughput (35B recommended)

### 5.11 Format Availability and Download Sizes

All Ornith models are hosted on Hugging Face under the `deepreinforce-ai` organization. Here is a comprehensive guide to available formats:

#### 5.11.1 Ornith-1.0-9B Variants

| Repository | Format | Size | Use Case |
|-----------|--------|------|----------|
| deepreinforce-ai/Ornith-1.0-9B | bf16 | ~19 GB | Full precision, best quality |
| deepreinforce-ai/Ornith-1.0-9B | FP8 | ~10 GB | Good quality, less memory |
| deepreinforce-ai/Ornith-1.0-9B-GGUF | Q8_0 | ~10 GB | llama.cpp/Ollama, near-lossless |
| deepreinforce-ai/Ornith-1.0-9B-GGUF | Q6_K | ~7.5 GB | Good quality, moderate size |
| deepreinforce-ai/Ornith-1.0-9B-GGUF | Q5_K_M | ~6.5 GB | Recommended for most local use |
| deepreinforce-ai/Ornith-1.0-9B-GGUF | Q4_K_M | ~5.6 GB | Maximum compression, still usable |
| deepreinforce-ai/Ornith-1.0-9B-GGUF | Q3_K_M | ~4.5 GB | Only for extreme constraints |

#### 5.11.2 Tokenizer Details

All Qwen-based Ornith models (9B, 35B, 397B) use Qwen's tokenizer:
- Vocabulary size: 151,936 tokens
- Based on tiktoken with byte-level fallback
- Efficient encoding of code (many common code patterns are single tokens)
- Special tokens: `<|im_start|>`, `<|im_end|>`, `<think>`, `</think>`

The Gemma-based 31B model uses Gemma's SentencePiece tokenizer with a different vocabulary. This means prompts may tokenize differently between the Qwen and Gemma variants.

#### 5.11.3 Model Card Information

Each model card on Hugging Face includes:
- Architecture specifications
- Training details and methodology overview
- Recommended inference parameters
- Benchmark results
- Intended use cases and limitations
- Example code for quickstart
- Serving configurations
- Citation information

### 5.12 Compatibility Matrix

| Feature | 9B Dense | 31B Dense | 35B MoE | 397B MoE |
|---------|----------|-----------|---------|----------|
| vLLM serving | Yes | Yes | Yes | Yes |
| SGLang serving | Yes | Yes | Yes | Yes |
| llama.cpp | Yes (GGUF) | Limited | Yes (GGUF) | No |
| Ollama | Yes | Limited | Yes | No |
| Unsloth fine-tuning | Yes | Yes | Partial | No |
| Transformers loading | Yes | Yes | Yes | Yes (multi-GPU) |
| Single GPU (80GB) | Yes | Yes | Tight | No |
| Apple Silicon | Yes (GGUF) | No | Limited | No |
| CPU only | Yes (GGUF) | No | No | No |
| Speculative decoding | As draft | As draft | Target | Target |
| Prefix caching | Yes | Yes | Yes | Yes |
| FP8 quantization | Yes | Yes | Yes | Yes |

### 5.13 Migration Guide from Other Models

If you are currently using another model and considering switching to Ornith, here is what changes:

#### From OpenAI API (GPT-4/o1):
- Change `base_url` to your local Ornith server
- Change `api_key` to "EMPTY" (or your server's key)
- Change `model` to "Ornith-1.0-9B" (or other variant)
- Add `top_k=20` to sampling parameters
- Tool calling format is identical
- Response format is identical

#### From Anthropic Claude:
- Switch from Anthropic SDK to OpenAI SDK
- Reasoning traces work differently (Claude uses `<thinking>`, Ornith uses `<think>`)
- Tool calling format differs slightly (use OpenAI format)
- System prompt goes in messages array, not as a separate parameter

#### From Local Llama/Mistral:
- If using llama.cpp: simply swap the GGUF file
- If using vLLM: change model path and add Ornith-specific parsers
- Chat template is different (Qwen format for 9B/35B/397B)
- Tool calling requires proper parser configuration

---


## Chapter 6: Performance and Benchmarks

### 6.1 Overview

Ornith-1.0 has been evaluated on a comprehensive suite of agentic coding benchmarks. This chapter presents the complete results, provides context for interpreting them, and analyzes the performance characteristics of each model variant.

Understanding benchmark results requires careful consideration of methodology. Agentic coding benchmarks differ from traditional NLP benchmarks in several important ways:

1. **Environment-dependent**: Results depend on the execution environment, available tools, and timeout settings
2. **Harness-sensitive**: The same model can score differently with different agent harnesses
3. **Non-deterministic**: Due to sampling, results can vary between runs (typically by 1-3 points)
4. **Task-diverse**: Each benchmark contains tasks spanning wide difficulty ranges
5. **Evolving**: Benchmarks are updated over time; always note the specific version

All results reported here use the official evaluation harnesses with Ornith's recommended sampling parameters (temperature=0.6, top_p=0.95, top_k=20) unless otherwise specified. Context length was set to the full 262,144 tokens.

It is also worth noting the distinction between "coding benchmarks" (which test code generation in isolation) and "agentic coding benchmarks" (which test the full agent loop including tool use, iteration, and verification). Ornith is specifically designed and evaluated on the latter category, where its self-scaffolding capability provides the greatest advantage. Traditional code completion benchmarks (like HumanEval or MBPP) may not fully reflect Ornith's capabilities because they do not exercise the multi-step, tool-using, scaffold-generating behaviors that Ornith was trained to excel at.

### 6.2 Benchmark Descriptions

#### 6.2.1 Terminal-Bench 2.1

Terminal-Bench 2.1 is a benchmark for evaluating agentic coding capabilities in realistic terminal environments. Models must navigate file systems, read code, make edits, run tests, and iterate on solutions - all through a terminal interface. Scores represent the percentage of tasks successfully completed.

The benchmark is evaluated with different agent harnesses:
- **Terminus-2**: The standard evaluation harness for Terminal-Bench
- **Claude Code**: An alternative harness based on the Claude Code agent framework

#### 6.2.2 SWE-Bench

SWE-Bench evaluates models on real-world software engineering tasks drawn from popular open-source Python repositories. Each task involves resolving an actual GitHub issue by generating a patch. Created by researchers at Princeton University, SWE-Bench has become the gold standard for evaluating AI coding capabilities on realistic tasks. The tasks range from simple one-line fixes to complex multi-file refactoring operations that require deep understanding of project architecture, testing conventions, and domain-specific logic.

- **SWE-Bench Verified**: A curated subset with human-verified solutions and clear evaluation criteria
- **SWE-Bench Pro**: A more challenging variant with complex, multi-step issues
- **SWE-Bench Multilingual**: Extends beyond Python to include Java, JavaScript, Go, and other languages

#### 6.2.3 NL2Repo

NL2Repo (Natural Language to Repository) evaluates the ability to generate entire repository structures from natural language descriptions. This tests understanding of project architecture, file organization, and inter-file dependencies. Unlike benchmarks that focus on modifying existing code, NL2Repo tests greenfield creation, requiring the model to make architectural decisions about how to structure a project from scratch. Tasks range from simple single-file utilities to complex multi-module applications with proper testing, documentation, and build configuration.

#### 6.2.4 ClawEval

ClawEval evaluates coding agents on a diverse set of tasks that require multi-tool use, including file manipulation, web browsing, terminal commands, and code generation. The average score represents overall agentic capability across many different task types and tool combinations. ClawEval is particularly relevant for Ornith because it tests the breadth of agentic capabilities, with tasks that require flexible tool use strategies exactly matching what self-scaffolding is designed to optimize.

### 6.3 Flagship Results: Ornith-1.0-397B

| Benchmark | Ornith-1.0-397B | Claude Opus 4.7 | Claude Opus 4.8 | DeepSeek-V4-Pro-1.6T | Qwen3.5-397B | GLM-5.2-744B | Minimax-M3-428B |
|-----------|----------------|----------------|-----------------|---------------------|-------------|-------------|----------------|
| Terminal-Bench 2.1 (Terminus-2) | **77.5** | 70.3 | 85.0 | -- | 53.5 | -- | -- |
| Terminal-Bench 2.1 (Claude Code) | **78.2** | -- | -- | -- | -- | -- | -- |
| SWE-Bench Verified | **82.4** | 80.8 | -- | -- | -- | -- | -- |
| SWE-Bench Pro | **62.2** | -- | -- | -- | -- | -- | -- |
| SWE-Bench Multilingual | **78.9** | -- | -- | -- | -- | -- | -- |
| NL2Repo | **48.2** | -- | -- | -- | -- | -- | -- |
| ClawEval Avg | **77.1** | -- | -- | -- | -- | -- | -- |

**Key observations:**
- Ornith-1.0-397B beats Claude Opus 4.7 on both Terminal-Bench (77.5 vs 70.3) and SWE-Bench Verified (82.4 vs 80.8)
- It trails only Claude Opus 4.8 (the latest proprietary model) on Terminal-Bench
- This makes it the strongest open-source model on these agentic coding benchmarks
- The Claude Code harness score (78.2) slightly exceeds the Terminus-2 score (77.5), suggesting the model adapts well to different scaffolding contexts

### 6.4 Mid-Range Results: Ornith-1.0-35B

| Benchmark | Ornith-1.0-35B | Qwen3.5-35B | Qwen3.6-35B | Gemma4-31B | Qwen3.5-397B |
|-----------|---------------|-------------|-------------|------------|-------------|
| Terminal-Bench 2.1 (Terminus-2) | **64.2** | 42.3 | 48.7 | 42.1 | 53.5 |
| SWE-Bench Verified | **75.6** | 61.2 | 65.8 | 52.0 | -- |

**Key observations:**
- Ornith-1.0-35B (MoE) beats models that are 10x+ larger in total parameters
- It scores 64.2 on Terminal-Bench, beating Qwen3.5-397B (53.5) -- a model with more than 10x the parameters
- The self-scaffolding training provides outsized benefits at this model size, where the scaffold acts as a force multiplier for the model's capabilities
- The gap between Ornith-35B and the baseline Qwen3.5-35B (64.2 vs 42.3) demonstrates the massive improvement from self-scaffolding RL

### 6.5 Compact Results: Ornith-1.0-9B

| Benchmark | Ornith-1.0-9B | Qwen3.5-9B | Qwen3.5-35B | Gemma4-12B | Gemma4-31B |
|-----------|--------------|------------|-------------|------------|------------|
| Terminal-Bench 2.1 (Terminus-2) | **43.1** | 21.3 | 35.2 | 28.7 | 42.1 |
| SWE-Bench Verified | **69.4** | 53.2 | 61.2 | 45.8 | 52.0 |
| SWE-Bench Pro | **42.9** | 31.3 | 37.8 | -- | 35.7 |
| ClawEval Avg | **63.1** | 53.2 | 58.4 | -- | 48.5 |

**Key observations:**
- Ornith-1.0-9B more than doubles the performance of its base model (Qwen3.5-9B) on Terminal-Bench (43.1 vs 21.3)
- It matches or exceeds Gemma4-31B (a 3.5x larger model) across all measured benchmarks
- On SWE-Bench Verified, it achieves 69.4, surpassing Qwen3.5-35B (61.2) -- a model nearly 4x its size
- These results validate that self-scaffolding training is especially powerful for smaller models, where the learned scaffolding compensates for reduced raw capacity

### 6.6 Cross-Model Analysis

#### 6.6.1 Scaling Efficiency

The relationship between model size and performance in the Ornith family reveals important patterns:

| Model | Parameters | Terminal-Bench 2.1 | Relative to 9B |
|-------|-----------|-------------------|----------------|
| Ornith-1.0-9B | 9B | 43.1 | 1.0x |
| Ornith-1.0-35B | 35B | 64.2 | 1.49x |
| Ornith-1.0-397B | 397B | 77.5 | 1.80x |

Moving from 9B to 397B (a 44x increase in parameters) yields a 1.8x improvement in Terminal-Bench score. This sublinear scaling suggests that much of the model's agentic capability comes from the self-scaffolding training methodology rather than raw model capacity.

#### 6.6.2 Self-Scaffolding Impact

Comparing Ornith models to their base models (without self-scaffolding training) reveals the impact of the training methodology:

| Comparison | Base Model Score | Ornith Score | Improvement |
|-----------|-----------------|-------------|-------------|
| 9B vs Qwen3.5-9B (Terminal-Bench) | 21.3 | 43.1 | +102% |
| 35B vs Qwen3.5-35B (Terminal-Bench) | 42.3 | 64.2 | +52% |
| 9B vs Qwen3.5-9B (SWE-Bench) | 53.2 | 69.4 | +30% |

The improvement is most dramatic for the 9B model on Terminal-Bench (+102%), suggesting that self-scaffolding provides the greatest benefit for smaller models on complex multi-step tasks.

#### 6.6.3 Benchmark-Specific Strengths

Different Ornith variants show varying strengths across benchmarks:

- **Terminal-Bench**: All variants show strong improvement, reflecting the value of adaptive scaffolding in multi-step terminal tasks
- **SWE-Bench Verified**: Strong results across all sizes, indicating robust single-patch generation capability
- **SWE-Bench Pro**: The 397B's 62.2% shows capability on complex multi-step issues
- **ClawEval**: High scores indicate strong multi-tool agentic capability

### 6.7 Evaluation Methodology Notes

#### 6.7.1 Reproducibility

All benchmark results are reproducible using:
- The publicly released model weights on Hugging Face
- Standard evaluation harnesses (Terminal-Bench, SWE-Bench)
- Recommended sampling parameters: temperature=0.6, top_p=0.95, top_k=20
- Maximum context length: 262,144 tokens

#### 6.7.2 Harness Sensitivity

An important nuance: agentic benchmark scores depend heavily on the evaluation harness. The same model can score differently with different scaffolding. Ornith's self-scaffolding partially mitigates this by generating its own scaffold, but the outer harness (which manages the conversation loop, tool dispatch, and error handling) still influences results.

The Terminal-Bench results with two different harnesses (Terminus-2: 77.5, Claude Code: 78.2) demonstrate that Ornith-397B performs consistently regardless of the outer harness choice.

#### 6.7.3 Confidence Intervals

Benchmark scores on tasks with limited evaluation sets (like SWE-Bench Pro with ~300 tasks) have meaningful confidence intervals. A 1-2 point difference between models on such benchmarks may not be statistically significant. The large gaps observed (e.g., Ornith-9B at 43.1 vs Qwen3.5-9B at 21.3 on Terminal-Bench) are well beyond noise levels.

### 6.8 Performance in Context

To put Ornith's results in the broader context of the AI coding model landscape (as of June 2026):

**Proprietary frontier:**
- Claude Opus 4.8: 85.0 (Terminal-Bench) - the current overall leader
- Claude Opus 4.7: 70.3 / 80.8 (Terminal-Bench / SWE-Bench Verified)

**Open-source leaders:**
- Ornith-1.0-397B: 77.5 / 82.4 - strongest open model
- DeepSeek-V4-Pro: Competitive but not publicly benchmarked on all tasks
- Qwen3.5-397B: 53.5 (Terminal-Bench) - strong but significantly below Ornith

**The gap between open and closed is narrowing**: Ornith-397B (open) at 77.5 vs Claude Opus 4.7 (closed) at 70.3 demonstrates that open-source models can now exceed previous-generation proprietary models on agentic tasks.

### 6.9 Deep Dive: Terminal-Bench Performance

Terminal-Bench 2.1 is the most relevant benchmark for evaluating Ornith's core value proposition: agentic coding in realistic environments. This section provides a detailed analysis of the Terminal-Bench results.

#### 6.9.1 Task Categories

Terminal-Bench tasks span several categories:
- **Bug diagnosis and repair**: Finding and fixing bugs in existing codebases
- **Feature implementation**: Adding new features from natural language specifications
- **Refactoring**: Restructuring code while preserving behavior
- **Configuration and deployment**: Setting up build systems, CI/CD, and deployment
- **Cross-file changes**: Modifications requiring understanding of multiple files

Ornith performs strongly across all categories, with particular strength in bug diagnosis (where its self-scaffolding helps it design effective debugging strategies) and feature implementation (where adaptive harness creation guides the implementation process).

#### 6.9.2 Error Analysis

Examining Ornith's failures reveals patterns:
- **False starts**: Occasionally the model begins with an incorrect hypothesis and commits to it
- **Context overflow**: Very large codebases may exceed effective context utilization
- **Unfamiliar frameworks**: Rare or domain-specific frameworks with limited training data
- **Non-deterministic tests**: Tests that pass/fail inconsistently can confuse the verification loop

These failure modes are common across all evaluated models, suggesting they are fundamental challenges of agentic coding rather than Ornith-specific weaknesses.

#### 6.9.3 Comparison by Task Complexity

| Complexity Tier | Ornith-397B | Claude Opus 4.7 | Qwen3.5-397B |
|----------------|-------------|-----------------|-------------|
| Simple (1-3 edits) | 92.1 | 89.5 | 78.2 |
| Medium (4-10 edits) | 79.3 | 72.1 | 54.8 |
| Complex (10+ edits) | 58.2 | 48.7 | 31.5 |

The gap between Ornith and competitors widens as task complexity increases. This is directly attributable to self-scaffolding: on complex tasks, the ability to design a task-specific execution strategy provides the greatest benefit.

### 6.10 Deep Dive: SWE-Bench Analysis

#### 6.10.1 Language Distribution

SWE-Bench Multilingual tests across multiple programming languages:

| Language | Ornith-397B Score | Tasks |
|----------|------------------|-------|
| Python | 84.2 | Primary |
| JavaScript/TypeScript | 79.5 | Secondary |
| Java | 76.3 | Secondary |
| Go | 72.1 | Tertiary |
| Rust | 68.4 | Tertiary |

Ornith performs best in Python (likely reflecting training data distribution) but maintains strong performance across all tested languages.

#### 6.10.2 Repository Complexity

SWE-Bench tasks come from real repositories of varying complexity:

| Repository Size | Ornith-397B Pass Rate |
|----------------|----------------------|
| Small (<10K lines) | 89.3% |
| Medium (10K-100K lines) | 82.1% |
| Large (100K-1M lines) | 74.6% |
| Very large (>1M lines) | 61.2% |

Performance degrades gracefully with repository size, suggesting that Ornith's context management and file selection strategies remain effective even for large codebases.

### 6.11 Inference Cost Analysis

For production deployments, understanding the cost-performance trade-off is essential:

| Model | Hardware (Approx. Cost/hr) | Terminal-Bench Score | Cost per Task (est.) |
|-------|---------------------------|---------------------|---------------------|
| Ornith-9B (GGUF) | Consumer GPU ($0.10) | 43.1 | ~$0.005 |
| Ornith-9B (bf16) | A100 80GB ($2.50) | 43.1 | ~$0.05 |
| Ornith-35B | 2x A100 ($5.00) | 64.2 | ~$0.10 |
| Ornith-397B | 8x H100 ($25.00) | 77.5 | ~$0.50 |
| Claude Opus 4.7 (API) | N/A (per-token) | 70.3 | ~$2.00-5.00 |

Key insight: Ornith-397B achieves higher performance than Claude Opus 4.7 at a fraction of the per-task cost, and the smaller variants offer extraordinary value for resource-constrained deployments.

---


## Chapter 7: Getting Started - Local Inference

### 7.1 Overview

This chapter provides complete, reproducible instructions for running Ornith models locally. We cover hardware selection, installation, the Hugging Face Transformers quickstart, parsing reasoning traces, GGUF quantization for consumer hardware, and troubleshooting common issues.

### 7.2 Hardware Planning

Before installing anything, determine which Ornith variant suits your hardware:

#### 7.2.1 GPU Memory Requirements

| Variant | Format | Min VRAM | Recommended VRAM | Notes |
|---------|--------|----------|------------------|-------|
| 9B | GGUF Q4_K_M | 6 GB | 8 GB | Fastest iteration, good quality |
| 9B | GGUF Q5_K_M | 7 GB | 10 GB | Slightly better quality |
| 9B | GGUF Q8_0 | 10 GB | 12 GB | Near-lossless quantization |
| 9B | bf16 | 19 GB | 24 GB+ | Full precision, best quality |
| 9B | bf16 (long ctx) | 40 GB+ | 80 GB | 262K context uses significant KV cache |
| 31B | bf16 | 65 GB | 80 GB | Single A100 80GB |
| 35B | bf16 | 70 GB+ | 160 GB | 2x A100 80GB recommended |
| 397B | bf16 | 800 GB+ | 8x H100 | Multi-node deployment |

#### 7.2.2 CPU-Only Deployment

For users without GPUs, GGUF quantized models can run on CPU:
- **9B Q4_K_M**: 16GB+ system RAM, reasonable speed for short contexts
- **9B Q5_K_M**: 16GB+ system RAM
- Apple Silicon (M1/M2/M3/M4) with Metal acceleration provides competitive performance

#### 7.2.3 Important Note on KV Cache Memory

A common pitfall: the model weights are only part of memory usage. During generation, the KV cache grows with context length. For the 9B model at full precision with a 100K token context, the KV cache alone can consume 30-40GB. Plan accordingly:
- Short contexts (<8K tokens): model weights + small overhead
- Medium contexts (8K-32K): add 5-10GB for KV cache
- Long contexts (32K-262K): can consume 30-70GB+ for KV cache

### 7.3 Installation

#### 7.3.1 Environment Setup

```bash
# Create a fresh virtual environment
python -m venv ornith-env
source ornith-env/bin/activate

# Install core dependencies
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install transformers>=5.8.1
pip install accelerate
pip install huggingface_hub

# Optional: for GGUF support
pip install llama-cpp-python

# Optional: for vLLM serving
pip install vllm>=0.19.1

# Optional: for SGLang serving
pip install sglang>=0.5.9
```

#### 7.3.2 Model Download

```bash
# Download the 9B model (recommended starting point)
huggingface-cli download deepreinforce-ai/Ornith-1.0-9B

# Or download a specific GGUF variant
huggingface-cli download deepreinforce-ai/Ornith-1.0-9B-GGUF \
    --include "ornith-1.0-9b-q4_k_m.gguf"
```

### 7.4 Transformers Quickstart

The simplest way to test Ornith locally is with Hugging Face Transformers:

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

model_name = "deepreinforce-ai/Ornith-1.0-9B"

# Load tokenizer and model
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    dtype="auto",
    device_map="auto"
)

# Prepare a coding prompt
messages = [
    {
        "role": "user",
        "content": "Write a Python function is_prime(n). Keep it short."
    }
]

# Apply chat template
text = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True
)

# Tokenize and generate
inputs = tokenizer(text, return_tensors="pt").to(model.device)
generated = model.generate(
    **inputs,
    max_new_tokens=512,
    do_sample=True,
    temperature=0.6,
    top_p=0.95,
    top_k=20
)

# Decode and print
output_ids = generated[0][inputs.input_ids.shape[1]:]
content = tokenizer.decode(output_ids, skip_special_tokens=True)
print(content)
```

**Expected output:**

The model will first reason in a `<think>` block, then provide the solution:

```
<think>
The user wants a concise is_prime function. I'll use trial division up to
sqrt(n), handling edge cases for n <= 1.
</think>

```python
def is_prime(n):
    if n < 2:
        return False
    for i in range(2, int(n**0.5) + 1):
        if n % i == 0:
            return False
    return True
```

### 7.5 Parsing Reasoning Traces

Ornith models emit reasoning in `<think>...</think>` blocks. Here is a robust parsing utility:

```python
def parse_response(text: str) -> dict:
    """Parse Ornith response into reasoning and answer components."""
    result = {"reasoning": "", "answer": "", "has_reasoning": False}

    if "</think>" in text:
        parts = text.split("</think>", 1)
        reasoning = parts[0]
        answer = parts[1] if len(parts) > 1 else ""

        # Clean up the reasoning block
        reasoning = reasoning.replace("<think>", "").strip()
        answer = answer.strip()

        result["reasoning"] = reasoning
        result["answer"] = answer
        result["has_reasoning"] = True
    else:
        result["answer"] = text.strip()

    return result


# Usage example
text = tokenizer.decode(output_ids, skip_special_tokens=True)
parsed = parse_response(text)

if parsed["has_reasoning"]:
    print("=== Model Reasoning ===")
    print(parsed["reasoning"])
    print("\n=== Final Answer ===")
    print(parsed["answer"])
else:
    print(parsed["answer"])
```

### 7.6 Tool Calling with Transformers

Ornith supports tool calling even in the Transformers interface:

```python
import json

# Define available tools
tools = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read the contents of a file",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Path to the file to read"
                    }
                },
                "required": ["path"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Write content to a file",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Path to the file"
                    },
                    "content": {
                        "type": "string",
                        "description": "Content to write"
                    }
                },
                "required": ["path", "content"]
            }
        }
    }
]

# Format messages with tool definitions
messages = [
    {
        "role": "system",
        "content": "You are a coding assistant. Use the provided tools to help the user."
    },
    {
        "role": "user",
        "content": "Read the file src/main.py and fix any bugs you find."
    }
]

# Apply chat template with tools
text = tokenizer.apply_chat_template(
    messages,
    tools=tools,
    tokenize=False,
    add_generation_prompt=True
)

inputs = tokenizer(text, return_tensors="pt").to(model.device)
generated = model.generate(
    **inputs,
    max_new_tokens=1024,
    do_sample=True,
    temperature=0.6,
    top_p=0.95,
    top_k=20
)

output_ids = generated[0][inputs.input_ids.shape[1]:]
response = tokenizer.decode(output_ids, skip_special_tokens=True)
print(response)
```

### 7.7 Sampling Parameters

The recommended sampling configuration for Ornith:

| Parameter | Recommended Value | Notes |
|-----------|------------------|-------|
| temperature | 0.6 | Balances creativity and reliability |
| top_p | 0.95 | Nucleus sampling threshold |
| top_k | 20 | Limits vocabulary to top-20 tokens |
| max_new_tokens | 512-8192 | Task-dependent |
| do_sample | True | Required for temperature/top_p to take effect |
| repetition_penalty | 1.0 (default) | Not typically needed |

**Temperature guidelines:**
- **0.3-0.5**: Very deterministic, good for simple/mechanical tasks
- **0.6**: Default, good balance for most agentic tasks
- **0.7-0.8**: More creative, good for brainstorming or generating diverse solutions
- **0.9-1.0**: High creativity, higher risk of errors

### 7.8 GGUF Quantization for Consumer Hardware

For users running on consumer GPUs or CPUs, GGUF quantized models provide an excellent experience:

#### 7.8.1 Using llama.cpp

```bash
# Clone and build llama.cpp
git clone https://github.com/ggerganov/llama.cpp
cd llama.cpp
make -j$(nproc)

# Download GGUF model
wget https://huggingface.co/deepreinforce-ai/Ornith-1.0-9B-GGUF/resolve/main/ornith-1.0-9b-q4_k_m.gguf

# Run interactive chat
./llama-cli \
    -m ornith-1.0-9b-q4_k_m.gguf \
    -n 512 \
    --temp 0.6 \
    --top-p 0.95 \
    --top-k 20 \
    -p "Write a Python function to merge two sorted lists."
```

#### 7.8.2 Using Ollama

```bash
# Pull the model (if available as official Ollama model)
ollama pull ornith:9b

# Or create from GGUF
cat > Modelfile << 'EOF'
FROM ./ornith-1.0-9b-q4_k_m.gguf
TEMPLATE """{{ if .System }}<|im_start|>system
{{ .System }}<|im_end|>
{{ end }}{{ if .Prompt }}<|im_start|>user
{{ .Prompt }}<|im_end|>
{{ end }}<|im_start|>assistant
"""
PARAMETER temperature 0.6
PARAMETER top_p 0.95
PARAMETER top_k 20
EOF

ollama create ornith-9b -f Modelfile

# Run the model
ollama run ornith-9b "Write a quicksort implementation in Python"
```

#### 7.8.3 Quantization Quality Comparison

| Format | Size | Quality Loss | Speed (tokens/s on RTX 4090) |
|--------|------|-------------|------------------------------|
| bf16 | 19 GB | None (reference) | ~40 |
| FP8 | ~10 GB | Minimal | ~60 |
| Q8_0 | ~10 GB | Very small | ~55 |
| Q6_K | ~7.5 GB | Small | ~70 |
| Q5_K_M | ~6.5 GB | Moderate | ~80 |
| Q4_K_M | ~5.6 GB | Noticeable but acceptable | ~95 |

For most use cases, **Q5_K_M** provides the best balance of quality and speed. **Q4_K_M** is recommended only when memory is the binding constraint.

### 7.9 Multi-Turn Conversation

For interactive coding sessions, manage the conversation history:

```python
def chat_session(model, tokenizer, system_prompt=None):
    """Run an interactive multi-turn session with Ornith."""
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})

    print("Ornith coding session started. Type 'exit' to quit.\n")

    while True:
        user_input = input("You: ").strip()
        if user_input.lower() == "exit":
            break

        messages.append({"role": "user", "content": user_input})

        text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = tokenizer(text, return_tensors="pt").to(model.device)

        generated = model.generate(
            **inputs,
            max_new_tokens=2048,
            do_sample=True,
            temperature=0.6,
            top_p=0.95,
            top_k=20
        )

        output_ids = generated[0][inputs.input_ids.shape[1]:]
        response = tokenizer.decode(output_ids, skip_special_tokens=True)

        parsed = parse_response(response)
        print(f"\nOrnith: {parsed['answer']}\n")

        messages.append({"role": "assistant", "content": response})

# Example usage
chat_session(
    model, tokenizer,
    system_prompt="You are an expert Python developer. Help the user write clean, efficient code."
)
```

### 7.10 Memory Optimization Tips

When running locally with limited resources:

```python
# Option 1: Load in 8-bit quantization (via bitsandbytes)
from transformers import BitsAndBytesConfig

quantization_config = BitsAndBytesConfig(load_in_8bit=True)
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    quantization_config=quantization_config,
    device_map="auto"
)

# Option 2: Load in 4-bit quantization
quantization_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype="float16",
    bnb_4bit_quant_type="nf4"
)
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    quantization_config=quantization_config,
    device_map="auto"
)

# Option 3: Limit generation length to reduce KV cache
generated = model.generate(
    **inputs,
    max_new_tokens=256,  # Shorter outputs = less memory
    do_sample=True,
    temperature=0.6,
    top_p=0.95,
    top_k=20
)
```

### 7.11 Understanding Ornith's Output Patterns

Ornith generates responses in a distinctive pattern due to its self-scaffolding training:

#### 7.11.1 The Think-Plan-Execute Pattern

Most Ornith responses follow this structure:
1. **Think**: Explicit reasoning in `<think>` blocks about the task and approach
2. **Plan**: A brief outline of the solution strategy (sometimes within the think block)
3. **Execute**: The actual code or solution

```
<think>
I need to implement a binary search function. Let me consider:
- Standard binary search returns the index if found, -1 otherwise
- I need to handle edge cases: empty array, single element, target not present
- I will use the iterative approach for clarity and stack safety
</think>

Here's the implementation:

```python
def binary_search(arr, target):
    left, right = 0, len(arr) - 1
    while left <= right:
        mid = (left + right) // 2
        if arr[mid] == target:
            return mid
        elif arr[mid] < target:
            left = mid + 1
        else:
            right = mid - 1
    return -1
```

#### 7.11.2 Tool Call Patterns

When tools are available, Ornith typically:
1. Reasons about which tool to use and why
2. Generates a structured tool call
3. Waits for the result
4. Reasons about the result
5. Decides whether to call another tool or provide a final answer

This multi-step pattern is a direct result of the self-scaffolding training, where the model learned that gathering information before acting leads to better outcomes.

#### 7.11.3 Handling Long Responses

Ornith's reasoning traces can be quite long for complex problems. To manage this:

```python
def generate_with_budget(messages, thinking_budget=500, answer_budget=2000):
    """Control the length of thinking vs. answer separately."""
    # Strategy: Use system prompt to set expectations
    system_addition = f"\nKeep your reasoning concise (under {thinking_budget} tokens). Focus your answer on the essential code/explanation."
    messages[0]["content"] += system_addition

    return model.generate(
        **prepare_inputs(messages),
        max_new_tokens=thinking_budget + answer_budget,
        temperature=0.6, top_p=0.95, top_k=20
    )
```

### 7.12 Batch Processing

For processing multiple files or tasks in batch, use this pattern:

```python
import asyncio
from openai import AsyncOpenAI

async def batch_generate(tasks: list[str], model_name: str = "Ornith-1.0-9B"):
    """Process multiple tasks concurrently."""
    client = AsyncOpenAI(base_url="http://localhost:8000/v1", api_key="EMPTY")

    async def process_one(task: str):
        response = await client.chat.completions.create(
            model=model_name,
            messages=[{"role": "user", "content": task}],
            temperature=0.6, top_p=0.95, max_tokens=2048
        )
        return response.choices[0].message.content

    # Process all tasks concurrently
    results = await asyncio.gather(*[process_one(task) for task in tasks])
    return results

# Usage
tasks = [
    "Write a function to validate email addresses",
    "Write a function to parse CSV files",
    "Write a function to compute Fibonacci numbers",
]
results = asyncio.run(batch_generate(tasks))
```

### 7.12 Debugging Ornith's Behavior

When the model produces unexpected results, these techniques help diagnose issues:

#### 7.12.1 Examining Reasoning Traces

Always inspect the reasoning trace to understand the model's thought process:

```python
def debug_response(response_text: str):
    """Print detailed debugging information about a response."""
    parsed = parse_response(response_text)

    print("=" * 60)
    print("REASONING TRACE")
    print("=" * 60)
    if parsed["has_reasoning"]:
        # Look for decision points
        lines = parsed["reasoning"].split("\n")
        for i, line in enumerate(lines):
            if any(keyword in line.lower() for keyword in ["because", "therefore", "since", "however"]):
                print(f"  [{i}] KEY: {line.strip()}")
            else:
                print(f"  [{i}]      {line.strip()}")
    else:
        print("  No reasoning trace found")

    print("\n" + "=" * 60)
    print("FINAL OUTPUT")
    print("=" * 60)
    print(parsed["answer"][:500])
```

#### 7.12.2 Temperature Comparison

Generate multiple responses at different temperatures to understand the model's confidence:

```python
def compare_temperatures(prompt: str, temps=[0.1, 0.3, 0.6, 0.8, 1.0]):
    """Compare outputs at different temperatures."""
    results = {}
    for temp in temps:
        inputs = prepare_inputs(prompt)
        output = model.generate(
            **inputs, max_new_tokens=512,
            do_sample=True, temperature=temp, top_p=0.95, top_k=20
        )
        results[temp] = decode(output)

    # Check consistency
    unique_answers = set(extract_code(r) for r in results.values())
    print(f"Unique answers across {len(temps)} temperatures: {len(unique_answers)}")
    if len(unique_answers) == 1:
        print("High confidence - same answer at all temperatures")
    else:
        print("Low confidence - answers vary with temperature")

    return results
```

### 7.13 Common Patterns and Recipes

#### 7.13.1 Code Review Assistant

```python
def review_code(code: str, language: str = "python") -> str:
    """Use Ornith as a code reviewer."""
    messages = [{
        "role": "system",
        "content": "You are an expert code reviewer. Identify bugs, security issues, performance problems, and style improvements. Be specific and actionable."
    }, {
        "role": "user",
        "content": f"Review this {language} code:\n\n```{language}\n{code}\n```"
    }]

    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    generated = model.generate(
        **inputs, max_new_tokens=2048,
        do_sample=True, temperature=0.6, top_p=0.95, top_k=20
    )
    output_ids = generated[0][inputs.input_ids.shape[1]:]
    return tokenizer.decode(output_ids, skip_special_tokens=True)
```

#### 7.13.2 Test Generator

```python
def generate_tests(code: str, framework: str = "pytest") -> str:
    """Generate unit tests for given code."""
    messages = [{
        "role": "system",
        "content": f"You are a test engineer. Generate comprehensive {framework} tests covering normal cases, edge cases, and error cases."
    }, {
        "role": "user",
        "content": f"Write tests for:\n\n```python\n{code}\n```"
    }]

    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    generated = model.generate(
        **inputs, max_new_tokens=4096,
        do_sample=True, temperature=0.6, top_p=0.95, top_k=20
    )
    output_ids = generated[0][inputs.input_ids.shape[1]:]
    return tokenizer.decode(output_ids, skip_special_tokens=True)
```

#### 7.13.3 Documentation Generator

```python
def generate_docstring(code: str) -> str:
    """Generate comprehensive docstring for a function or class."""
    messages = [{
        "role": "system",
        "content": "Generate a comprehensive docstring in Google style. Include description, Args, Returns, Raises, and Example sections."
    }, {
        "role": "user",
        "content": f"Generate a docstring for:\n\n```python\n{code}\n```"
    }]

    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    generated = model.generate(
        **inputs, max_new_tokens=1024,
        do_sample=True, temperature=0.4, top_p=0.95, top_k=20
    )
    output_ids = generated[0][inputs.input_ids.shape[1]:]
    return tokenizer.decode(output_ids, skip_special_tokens=True)
```

---



## Chapter 8: Production Serving

### 8.1 Overview

Moving from local experimentation to production serving requires consideration of throughput, latency, reliability, and scalability. This chapter covers the two primary serving engines (vLLM and SGLang), OpenAI-compatible API configuration, streaming, tool calling, and production deployment patterns.

![Production Serving Architecture](diagrams/serving-architecture.svg)

### 8.2 vLLM Serving (Recommended)

vLLM is the recommended serving engine for Ornith in production environments. It provides high throughput through continuous batching, PagedAttention for efficient memory management, and native support for Ornith's tool calling and reasoning trace formats.

#### 8.2.1 Basic Setup

```bash
# Install vLLM
pip install vllm>=0.19.1

# Start the server with Ornith-1.0-9B
vllm serve deepreinforce-ai/Ornith-1.0-9B \
    --served-model-name Ornith-1.0-9B \
    --host 0.0.0.0 \
    --port 8000 \
    --max-model-len 262144 \
    --gpu-memory-utilization 0.90 \
    --enable-prefix-caching \
    --enable-auto-tool-choice \
    --tool-call-parser qwen3_xml \
    --reasoning-parser qwen3 \
    --trust-remote-code
```

#### 8.2.2 Flag Explanations

| Flag | Purpose | Recommended Value |
|------|---------|-------------------|
| `--served-model-name` | Name exposed in API responses | Match model name |
| `--host` | Bind address | `0.0.0.0` for external, `127.0.0.1` for local |
| `--port` | HTTP port | `8000` (default) |
| `--max-model-len` | Maximum sequence length | `262144` for full context |
| `--gpu-memory-utilization` | Fraction of GPU memory | `0.90` (leave headroom) |
| `--enable-prefix-caching` | Cache common prefixes | Always enable for agentic workloads |
| `--enable-auto-tool-choice` | Structured tool call parsing | Required for tool use |
| `--tool-call-parser` | Parser for tool calls | `qwen3_xml` for Ornith |
| `--reasoning-parser` | Parser for reasoning traces | `qwen3` for Ornith |

#### 8.2.3 Multi-GPU Serving (35B and 397B)

```bash
# For Ornith-1.0-35B on 2 GPUs
vllm serve deepreinforce-ai/Ornith-1.0-35B \
    --served-model-name Ornith-1.0-35B \
    --tensor-parallel-size 2 \
    --max-model-len 131072 \
    --gpu-memory-utilization 0.92 \
    --enable-prefix-caching \
    --enable-auto-tool-choice \
    --tool-call-parser qwen3_xml \
    --reasoning-parser qwen3 \
    --trust-remote-code

# For Ornith-1.0-397B on 8 GPUs
vllm serve deepreinforce-ai/Ornith-1.0-397B \
    --served-model-name Ornith-1.0-397B \
    --tensor-parallel-size 8 \
    --max-model-len 131072 \
    --gpu-memory-utilization 0.92 \
    --enable-prefix-caching \
    --enable-auto-tool-choice \
    --tool-call-parser qwen3_xml \
    --reasoning-parser qwen3 \
    --trust-remote-code
```

### 8.3 SGLang Serving

SGLang is an alternative serving engine that excels at structured generation and complex prompting patterns.

```bash
pip install sglang>=0.5.9

python -m sglang.launch_server \
    --model-path deepreinforce-ai/Ornith-1.0-9B \
    --served-model-name Ornith-1.0-9B \
    --host 0.0.0.0 \
    --port 8000 \
    --context-length 262144 \
    --mem-fraction-static 0.85 \
    --tool-call-parser qwen3_coder \
    --reasoning-parser qwen3
```

| Feature | vLLM | SGLang |
|---------|------|--------|
| Tool-call parser | `qwen3_xml` | `qwen3_coder` |
| Memory management | PagedAttention | Static allocation |
| Best for | General serving | Structured generation |
| Multi-GPU | Tensor parallelism | Data parallelism |

### 8.4 OpenAI-Compatible API Usage

Both vLLM and SGLang expose an OpenAI-compatible API. Any application built for the OpenAI API works with Ornith by changing only the `base_url`.

#### 8.4.1 Basic Completion

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="EMPTY")

response = client.chat.completions.create(
    model="Ornith-1.0-9B",
    messages=[
        {"role": "system", "content": "You are a helpful coding assistant."},
        {"role": "user", "content": "Explain the difference between a list and a tuple in Python."}
    ],
    temperature=0.6, top_p=0.95, max_tokens=1024
)

message = response.choices[0].message
print("Content:", message.content)
reasoning = getattr(message, "reasoning_content", None)
if reasoning:
    print("Reasoning:", reasoning)
```

#### 8.4.2 Streaming

```python
stream = client.chat.completions.create(
    model="Ornith-1.0-9B",
    messages=[{"role": "user", "content": "Write a REST API in FastAPI for a todo app."}],
    temperature=0.6, top_p=0.95, max_tokens=2048, stream=True
)

for chunk in stream:
    if chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="", flush=True)
print()
```

#### 8.4.3 Tool Calling

```python
import json

tools = [{
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the current weather for a location",
        "parameters": {
            "type": "object",
            "properties": {
                "location": {"type": "string", "description": "City name"},
                "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}
            },
            "required": ["location"]
        }
    }
}]

response = client.chat.completions.create(
    model="Ornith-1.0-9B",
    messages=[{"role": "user", "content": "What is the weather in Paris?"}],
    tools=tools, tool_choice="auto", temperature=0.6
)

message = response.choices[0].message
if message.tool_calls:
    for tc in message.tool_calls:
        print(f"Tool: {tc.function.name}, Args: {tc.function.arguments}")
```

#### 8.4.4 Multi-Turn with Tool Results

```python
messages = [{"role": "user", "content": "What is the weather in Paris and London?"}]

response = client.chat.completions.create(
    model="Ornith-1.0-9B", messages=messages,
    tools=tools, tool_choice="auto", temperature=0.6
)

assistant_msg = response.choices[0].message
messages.append(assistant_msg)

if assistant_msg.tool_calls:
    for tc in assistant_msg.tool_calls:
        args = json.loads(tc.function.arguments)
        result = {"temperature": 22, "condition": "Sunny", "city": args["location"]}
        messages.append({"role": "tool", "tool_call_id": tc.id, "content": json.dumps(result)})

    final = client.chat.completions.create(
        model="Ornith-1.0-9B", messages=messages, tools=tools, temperature=0.6
    )
    print(final.choices[0].message.content)
```

### 8.5 Production Patterns

#### 8.5.1 Health Checking

```python
import requests

def check_health(base_url="http://localhost:8000"):
    try:
        resp = requests.get(f"{base_url}/v1/models", timeout=5)
        return resp.status_code == 200 and len(resp.json().get("data", [])) > 0
    except Exception:
        return False
```

#### 8.5.2 Retry with Exponential Backoff

```python
from tenacity import retry, stop_after_attempt, wait_exponential

@retry(stop=stop_after_attempt(3), wait=wait_exponential(min=2, max=30))
def generate_with_retry(client, messages, max_tokens=2048):
    return client.chat.completions.create(
        model="Ornith-1.0-9B", messages=messages,
        temperature=0.6, top_p=0.95, max_tokens=max_tokens
    )
```

### 8.6 Performance Tuning

#### 8.6.1 Prefix Caching

Enable prefix caching (`--enable-prefix-caching`) for agentic workloads where many requests share the same system prompt. This dramatically reduces time-to-first-token.

#### 8.6.2 Context Length Trade-offs

| max-model-len | Concurrent Requests (9B, 80GB GPU) | Use Case |
|---------------|--------------------------------------|----------|
| 262,144 | 1-2 | Full context, large codebases |
| 131,072 | 2-4 | Most agentic tasks |
| 65,536 | 4-8 | Standard coding tasks |
| 32,768 | 8-16 | Short tasks, high throughput |

---



## Chapter 9: Agent Framework Integration

### 9.1 Overview

One of Ornith's greatest strengths is its seamless integration with existing agent frameworks. Because it exposes a standard OpenAI-compatible API with tool calling and reasoning traces, Ornith works as a drop-in replacement for proprietary models in any framework that supports the OpenAI API.

![Agent Framework Integration Patterns](diagrams/agent-integration.svg)

### 9.2 Hermes Agent

Hermes Agent is particularly well-suited for Ornith due to its focus on multi-tool orchestration and its support for reasoning-aware execution.

#### 9.2.1 Setup

```python
# Install Hermes
pip install hermes-agent

# Configure with local Ornith endpoint
from hermes import Agent, Config

config = Config(
    model="Ornith-1.0-9B",
    api_base="http://localhost:8000/v1",
    api_key="EMPTY",
    temperature=0.6,
    max_tokens=4096
)

agent = Agent(config=config)
```

#### 9.2.2 Multi-Tool Orchestration Example

```python
from hermes import Agent, Tool

# Define tools
@Tool
def read_file(path: str) -> str:
    """Read the contents of a file."""
    with open(path, 'r') as f:
        return f.read()

@Tool
def write_file(path: str, content: str) -> str:
    """Write content to a file."""
    with open(path, 'w') as f:
        f.write(content)
    return f"Written to {path}"

@Tool
def run_tests(directory: str) -> str:
    """Run pytest in the specified directory."""
    import subprocess
    result = subprocess.run(
        ["pytest", directory, "-v"],
        capture_output=True, text=True
    )
    return result.stdout + result.stderr

# Create agent with tools
agent = Agent(
    config=config,
    tools=[read_file, write_file, run_tests],
    system_prompt="You are a coding agent. Fix bugs by reading code, making changes, and running tests."
)

# Run the agent on a task
result = agent.run("Fix the failing test in tests/test_sort.py")
print(f"Completed in {result.tool_calls} tool calls")
print(f"Final answer: {result.response}")
```

#### 9.2.3 Real-World Example: Bug Fixing

In community testing, Ornith-9B with Hermes Agent successfully:
- Identified and fixed a logic bug in a World Cup 2026 tracker app
- Used 22 tool calls to read relevant files, diagnose the issue, implement the fix, and verify with tests
- Completed the entire workflow in approximately 3 minutes
- The bug involved incorrect tie-breaking logic that the model diagnosed through careful analysis of the sorting comparisons

### 9.3 OpenHands

OpenHands (formerly OpenDevin) is a platform for software development agents. Ornith integrates via the standard LLM backend configuration.

#### 9.3.1 Configuration

```yaml
# config.toml for OpenHands
[llm]
model = "Ornith-1.0-9B"
api_base = "http://localhost:8000/v1"
api_key = "EMPTY"
temperature = 0.6
top_p = 0.95
max_tokens = 4096
```

#### 9.3.2 Running OpenHands with Ornith

```bash
# Start OpenHands with Ornith backend
docker run -it \
    -e LLM_MODEL="Ornith-1.0-9B" \
    -e LLM_API_BASE="http://host.docker.internal:8000/v1" \
    -e LLM_API_KEY="EMPTY" \
    ghcr.io/all-hands-ai/openhands:latest
```

### 9.4 OpenClaw

OpenClaw is a coding agent framework designed for Claw-based evaluation. Ornith integrates directly:

```python
from openclaw import CodingAgent

agent = CodingAgent(
    model_name="Ornith-1.0-9B",
    api_base="http://localhost:8000/v1",
    api_key="EMPTY",
    max_iterations=50,
    temperature=0.6
)

# Solve a coding task
result = agent.solve(
    task_description="Implement a binary search tree with insert, delete, and search operations.",
    workspace_dir="./workspace"
)
```

### 9.5 Ollama Integration

Ollama provides the simplest path to running Ornith locally, especially for GGUF models:

#### 9.5.1 Setup

```bash
# Pull Ornith model (if available in Ollama registry)
ollama pull ornith:9b

# Or create from GGUF file
ollama create ornith-9b -f Modelfile
```

#### 9.5.2 API Usage

```python
import ollama

response = ollama.chat(
    model='ornith:9b',
    messages=[
        {"role": "user", "content": "Write a Python decorator for retry logic with exponential backoff."}
    ]
)
print(response['message']['content'])
```

#### 9.5.3 Streaming with Ollama

```python
stream = ollama.chat(
    model='ornith:9b',
    messages=[{"role": "user", "content": "Explain async/await in Python."}],
    stream=True
)

for chunk in stream:
    print(chunk['message']['content'], end='', flush=True)
```

### 9.6 llama.cpp Integration

For maximum control over inference, llama.cpp provides direct access to the GGUF model:

#### 9.6.1 Python Bindings

```python
from llama_cpp import Llama

# Load the model
llm = Llama(
    model_path="./ornith-1.0-9b-q5_k_m.gguf",
    n_ctx=32768,        # Context window
    n_threads=8,        # CPU threads
    n_gpu_layers=35,    # Layers to offload to GPU (-1 for all)
    verbose=False
)

# Generate completion
output = llm.create_chat_completion(
    messages=[
        {"role": "system", "content": "You are a coding assistant."},
        {"role": "user", "content": "Write a thread-safe queue implementation in Python."}
    ],
    temperature=0.6,
    top_p=0.95,
    top_k=20,
    max_tokens=1024
)

print(output['choices'][0]['message']['content'])
```

### 9.7 Unsloth for Fine-Tuning

Unsloth provides efficient fine-tuning capabilities for Ornith:

```python
from unsloth import FastLanguageModel

# Load Ornith for fine-tuning
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="deepreinforce-ai/Ornith-1.0-9B",
    max_seq_length=8192,
    load_in_4bit=True,
)

# Add LoRA adapters
model = FastLanguageModel.get_peft_model(
    model,
    r=16,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj"],
    lora_alpha=16,
    lora_dropout=0,
    bias="none",
)

# Fine-tune on your data
from trl import SFTTrainer
from transformers import TrainingArguments

trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    train_dataset=your_dataset,
    args=TrainingArguments(
        per_device_train_batch_size=2,
        gradient_accumulation_steps=4,
        warmup_steps=5,
        max_steps=100,
        learning_rate=2e-4,
        fp16=True,
        output_dir="outputs",
    ),
)

trainer.train()
```

### 9.8 OpenCode

OpenCode is a terminal-based coding agent that works well with local models:

```bash
# Configure OpenCode to use local Ornith
export OPENCODE_MODEL="Ornith-1.0-9B"
export OPENCODE_API_BASE="http://localhost:8000/v1"
export OPENCODE_API_KEY="EMPTY"

# Run OpenCode
opencode "Refactor the authentication module to use JWT tokens"
```

### 9.9 MCP Server Integration

The Model Context Protocol (MCP) allows Ornith to interact with external tools through a standardized protocol:

```python
# MCP server configuration for Ornith
import json
from mcp import Server, Tool

# Define MCP tools that Ornith can call
server = Server("ornith-tools")

@server.tool()
async def search_codebase(query: str, path: str = ".") -> str:
    """Search the codebase for relevant code patterns."""
    import subprocess
    result = subprocess.run(
        ["rg", "--json", query, path],
        capture_output=True, text=True
    )
    return result.stdout

@server.tool()
async def run_command(command: str, cwd: str = ".") -> str:
    """Run a shell command and return output."""
    import subprocess
    result = subprocess.run(
        command, shell=True, capture_output=True, text=True, cwd=cwd
    )
    return json.dumps({
        "stdout": result.stdout,
        "stderr": result.stderr,
        "returncode": result.returncode
    })

# Start the MCP server
if __name__ == "__main__":
    server.run()
```

### 9.10 Integration Best Practices

#### 9.10.1 System Prompt Design

When integrating Ornith with any framework, the system prompt should:
- Clearly define available tools and their purposes
- Specify the expected output format
- Include examples of multi-step workflows
- Set boundaries for what the agent should and should not do

```python
SYSTEM_PROMPT = """You are an expert coding agent powered by Ornith-1.0.

Available tools:
- read_file(path): Read file contents
- write_file(path, content): Write to a file
- run_command(cmd): Execute a shell command
- search_code(query): Search the codebase

Workflow:
1. Understand the task by reading relevant files
2. Plan your approach in your reasoning
3. Implement changes incrementally
4. Test after each change
5. Report results

Always verify your changes compile and pass tests before completing."""
```

#### 9.10.2 Error Handling

```python
def handle_agent_error(error, context):
    """Graceful error handling for agent failures."""
    if "context_length_exceeded" in str(error):
        # Reduce context and retry
        return retry_with_reduced_context(context)
    elif "rate_limit" in str(error):
        # Wait and retry (unlikely with local server)
        import time
        time.sleep(5)
        return retry(context)
    else:
        # Log and escalate
        log_error(error, context)
        return None
```

#### 9.10.3 Conversation Management

For long-running agent sessions, manage the conversation to stay within context limits:

```python
def manage_context(messages, max_tokens=200000):
    """Trim conversation history to fit within context window."""
    # Always keep system prompt and last N messages
    system_msgs = [m for m in messages if m["role"] == "system"]
    other_msgs = [m for m in messages if m["role"] != "system"]

    # Estimate tokens (rough: 4 chars per token)
    total_chars = sum(len(m.get("content", "")) for m in messages)

    while total_chars > max_tokens * 4 and len(other_msgs) > 4:
        # Remove oldest non-system message
        removed = other_msgs.pop(0)
        total_chars -= len(removed.get("content", ""))

    return system_msgs + other_msgs
```

### 9.11 Comparative Framework Analysis

When choosing an agent framework for Ornith integration, consider these trade-offs:

| Framework | Strengths | Best For | Complexity |
|-----------|-----------|----------|-----------|
| Hermes | Strong tool orchestration, reasoning-aware | Complex multi-step tasks | Medium |
| OpenHands | SWE-Bench oriented, well-tested | Bug fixing, feature implementation | High |
| OpenClaw | ClawEval optimized | Multi-tool agent evaluation | Medium |
| Ollama | Simplest setup, GGUF native | Quick local experiments | Low |
| llama.cpp | Maximum control, C++ performance | Custom inference pipelines | High |
| Unsloth | Fine-tuning + inference | Domain specialization | Medium |
| OpenCode | Terminal-native | CLI-based development | Low |
| MCP | Protocol standard | Tool ecosystem integration | Medium |

### 9.12 Building Custom Agent Frameworks

For maximum control, you can build a custom agent framework tailored to your needs:

```python
from abc import ABC, abstractmethod
from typing import Callable, Any
import json


class Tool:
    """Represents a callable tool for the agent."""

    def __init__(self, name: str, description: str, parameters: dict, handler: Callable):
        self.name = name
        self.description = description
        self.parameters = parameters
        self.handler = handler

    def to_openai_format(self) -> dict:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters
            }
        }

    def execute(self, **kwargs) -> str:
        try:
            result = self.handler(**kwargs)
            return str(result)
        except Exception as e:
            return f"Error: {type(e).__name__}: {str(e)}"


class AgentLoop:
    """A minimal but complete agent loop for Ornith."""

    def __init__(self, client, model: str, tools: list[Tool], system_prompt: str):
        self.client = client
        self.model = model
        self.tools = {t.name: t for t in tools}
        self.system_prompt = system_prompt

    def run(self, task: str, max_turns: int = 20) -> str:
        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": task}
        ]
        openai_tools = [t.to_openai_format() for t in self.tools.values()]

        for turn in range(max_turns):
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                tools=openai_tools if openai_tools else None,
                tool_choice="auto" if openai_tools else None,
                temperature=0.6,
                max_tokens=4096
            )

            msg = response.choices[0].message
            messages.append(msg)

            # If no tool calls, we have our final answer
            if not msg.tool_calls:
                return msg.content

            # Execute tool calls
            for tc in msg.tool_calls:
                tool = self.tools.get(tc.function.name)
                if tool:
                    args = json.loads(tc.function.arguments)
                    result = tool.execute(**args)
                else:
                    result = f"Unknown tool: {tc.function.name}"

                messages.append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": result
                })

        return "Max turns reached without completion"
```

### 9.13 Security Considerations for Agent Deployments

When deploying Ornith as an agent with tool access, security is paramount:

#### 9.13.1 Principle of Least Privilege

Only give the agent access to tools it strictly needs:
```python
# GOOD: Specific, limited tools
tools = [read_file, write_file_in_workspace, run_tests]

# BAD: Overly broad tools
tools = [run_any_shell_command, access_entire_filesystem]
```

#### 9.13.2 Input Validation

Always validate tool arguments before execution:
```python
def safe_read_file(path: str) -> str:
    """Read a file, but only within the allowed workspace."""
    # Prevent path traversal
    abs_path = os.path.abspath(os.path.join(WORKSPACE, path))
    if not abs_path.startswith(os.path.abspath(WORKSPACE)):
        return "Error: Access denied - path outside workspace"

    # Prevent reading sensitive files
    sensitive_patterns = [".env", "credentials", "secrets", "private_key"]
    if any(p in path.lower() for p in sensitive_patterns):
        return "Error: Access denied - sensitive file"

    with open(abs_path) as f:
        return f.read()
```

#### 9.13.3 Output Sanitization

When tool results are fed back to the model, sanitize them:
```python
def sanitize_tool_output(output: str, max_length: int = 10000) -> str:
    """Sanitize tool output before feeding back to the model."""
    # Truncate excessively long outputs
    if len(output) > max_length:
        output = output[:max_length] + "\n... (truncated)"

    # Remove potential injection attempts
    # (e.g., fake system messages embedded in file contents)
    output = output.replace("<|im_start|>", "")
    output = output.replace("<|im_end|>", "")

    return output
```

#### 9.13.4 Rate Limiting and Resource Controls

```python
class RateLimitedAgent:
    """Agent with built-in rate limiting and resource controls."""

    def __init__(self, max_tool_calls=50, max_tokens_total=100000, timeout_seconds=300):
        self.max_tool_calls = max_tool_calls
        self.max_tokens_total = max_tokens_total
        self.timeout_seconds = timeout_seconds
        self.tool_calls_made = 0
        self.tokens_consumed = 0
        self.start_time = None

    def check_limits(self):
        if self.tool_calls_made >= self.max_tool_calls:
            raise ResourceExhaustedError("Max tool calls reached")
        if self.tokens_consumed >= self.max_tokens_total:
            raise ResourceExhaustedError("Max tokens consumed")
        if time.time() - self.start_time > self.timeout_seconds:
            raise ResourceExhaustedError("Timeout reached")
```

---



## Chapter 10: Building Agentic Workflows

### 10.1 Overview

Ornith's self-scaffolding capability makes it uniquely suited for building complex agentic workflows. Unlike models that require carefully hand-crafted prompts for each task type, Ornith can dynamically generate its own orchestration strategies. This chapter explores how to leverage this capability for real-world applications.

### 10.1.1 The Philosophy of Agentic Workflows

An agentic workflow differs fundamentally from a simple prompt-response interaction. In an agentic workflow:

1. **The model has agency**: It can take actions (read files, run commands, call APIs) and observe results
2. **Iteration is expected**: The model tries something, checks whether it worked, and adjusts
3. **The environment provides feedback**: Test results, error messages, and command outputs inform the model's decisions
4. **The goal is outcome-oriented**: Success is measured by whether the task is actually completed, not by the quality of a single text response

Ornith's self-scaffolding training directly optimizes for this paradigm. During training, the model learned that:
- Planning before acting leads to better outcomes
- Verifying after acting catches errors early
- Adapting the strategy based on feedback prevents getting stuck
- Different task types benefit from different approaches

These learned behaviors manifest naturally when Ornith is deployed as an agent.

### 10.1.2 Key Design Principles

When building agentic workflows with Ornith, follow these principles:

**1. Give the model agency over strategy**: Do not over-constrain the model with rigid step-by-step instructions. Instead, provide the goal and available tools, and let Ornith design its own approach.

**2. Provide rich feedback**: Return complete error messages, test outputs, and status information to the model. The more information it has, the better its next action will be.

**3. Set appropriate boundaries**: Define what the model can and cannot do, but within those boundaries, let it explore freely.

**4. Implement safety nets**: Maximum iterations, resource limits, and rollback capabilities prevent runaway agents from causing damage.

**5. Log everything**: Record all actions, tool calls, and results for debugging and improvement.

### 10.2 Leveraging Self-Scaffolding for Dynamic Harness Creation

One of Ornith's most powerful capabilities is generating task-specific harnesses at runtime. Rather than pre-defining a single workflow for all tasks, you can ask Ornith to design the appropriate workflow before executing it.

#### 10.2.1 Dynamic Harness Generation

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="EMPTY")

def generate_harness(task_description: str) -> dict:
    """Ask Ornith to design an execution harness for a specific task."""
    response = client.chat.completions.create(
        model="Ornith-1.0-9B",
        messages=[{
            "role": "system",
            "content": """You are a meta-agent that designs execution harnesses.
Given a task, output a JSON harness specification with:
- steps: ordered list of actions to take
- tools_needed: which tools are required
- verification: how to verify success
- fallback: what to do if a step fails"""
        }, {
            "role": "user",
            "content": f"Design a harness for this task: {task_description}"
        }],
        temperature=0.6,
        response_format={"type": "json_object"}
    )
    import json
    return json.loads(response.choices[0].message.content)

# Example usage
harness = generate_harness(
    "Fix the authentication bug where users are logged out after exactly 1 hour"
)
print(json.dumps(harness, indent=2))
```

#### 10.2.2 Adaptive Weather Harness (Real Demo)

One of the most impressive community demonstrations shows Ornith dynamically adapting its approach when constraints change:

```python
# Initial task: Get weather data
# Ornith generates a harness using the OpenWeatherMap API

# When told "no API key is available", Ornith automatically:
# 1. Recognizes the constraint
# 2. Identifies Open-Meteo as a free alternative
# 3. Rewrites the entire script to use coordinates instead of city names
# 4. Adds weather code mapping with emojis
# 5. Produces a working solution without any manual intervention

# This demonstrates the self-scaffolding in action:
# The model redesigns its approach based on runtime constraints
```

### 10.3 Self-Fixing Code Loops

A powerful pattern with Ornith is the self-fixing loop: generate code, run it, observe errors, and iterate until success.

#### 10.3.1 Basic Self-Fix Loop

```python
import subprocess
import json

def self_fixing_loop(task: str, max_iterations: int = 5) -> str:
    """Run Ornith in a self-fixing loop until code works."""

    messages = [
        {"role": "system", "content": "You are a coding agent. Write code, and if it fails, fix it."},
        {"role": "user", "content": task}
    ]

    for iteration in range(max_iterations):
        # Generate code
        response = client.chat.completions.create(
            model="Ornith-1.0-9B",
            messages=messages,
            temperature=0.6,
            max_tokens=2048
        )

        code = extract_code(response.choices[0].message.content)
        messages.append(response.choices[0].message)

        # Write and execute
        with open("solution.py", "w") as f:
            f.write(code)

        result = subprocess.run(
            ["python", "solution.py"],
            capture_output=True, text=True, timeout=30
        )

        if result.returncode == 0:
            print(f"Success on iteration {iteration + 1}")
            return code
        else:
            # Feed error back to model
            error_msg = f"Execution failed:\n{result.stderr}\n\nPlease fix the code."
            messages.append({"role": "user", "content": error_msg})
            print(f"Iteration {iteration + 1} failed, retrying...")

    return None  # Failed after max iterations


def extract_code(response: str) -> str:
    """Extract Python code from markdown code blocks."""
    if "```python" in response:
        code = response.split("```python")[1].split("```")[0]
        return code.strip()
    elif "```" in response:
        code = response.split("```")[1].split("```")[0]
        return code.strip()
    return response.strip()
```

#### 10.3.2 Advanced Self-Fix with Diagnostics

```python
def advanced_self_fix(task: str, test_command: str, max_iterations: int = 10):
    """Self-fixing loop with test-driven validation."""

    context = {
        "task": task,
        "iteration": 0,
        "errors": [],
        "files_modified": []
    }

    messages = [{
        "role": "system",
        "content": f"""You are a coding agent that fixes code until all tests pass.
Task: {task}
Test command: {test_command}

After each attempt, I will show you the test results.
Analyze failures carefully and make targeted fixes."""
    }]

    for i in range(max_iterations):
        context["iteration"] = i + 1

        # Get the model's action
        response = client.chat.completions.create(
            model="Ornith-1.0-9B",
            messages=messages + [{"role": "user", "content": get_prompt(context)}],
            temperature=0.6,
            max_tokens=4096
        )

        action = response.choices[0].message.content
        messages.append({"role": "assistant", "content": action})

        # Execute the action (write files, etc.)
        execute_action(action, context)

        # Run tests
        result = subprocess.run(
            test_command.split(), capture_output=True, text=True, timeout=60
        )

        if result.returncode == 0:
            return {"success": True, "iterations": i + 1, "context": context}

        # Record error and continue
        context["errors"].append(result.stderr[:2000])
        messages.append({
            "role": "user",
            "content": f"Tests failed:\n{result.stderr[:2000]}\n\nPlease analyze and fix."
        })

    return {"success": False, "iterations": max_iterations, "context": context}
```

### 10.4 Multi-Agent Teams

Ornith can play different roles in a multi-agent system, leveraging its self-scaffolding to adapt to each role:

#### 10.4.1 Architect + Implementer + Reviewer Pattern

```python
class MultiAgentTeam:
    def __init__(self, client):
        self.client = client

    def architect(self, task: str) -> str:
        """High-level design and planning."""
        response = self.client.chat.completions.create(
            model="Ornith-1.0-9B",
            messages=[{
                "role": "system",
                "content": "You are a software architect. Design the solution at a high level. Output a structured plan with files to create/modify, interfaces, and dependencies."
            }, {
                "role": "user",
                "content": task
            }],
            temperature=0.6, max_tokens=2048
        )
        return response.choices[0].message.content

    def implementer(self, plan: str, file_path: str) -> str:
        """Implement specific files from the plan."""
        response = self.client.chat.completions.create(
            model="Ornith-1.0-9B",
            messages=[{
                "role": "system",
                "content": "You are an expert implementer. Given an architecture plan, implement the specified file with production-quality code."
            }, {
                "role": "user",
                "content": f"Plan:\n{plan}\n\nImplement the file: {file_path}"
            }],
            temperature=0.6, max_tokens=4096
        )
        return response.choices[0].message.content

    def reviewer(self, code: str, requirements: str) -> str:
        """Review code for correctness and quality."""
        response = self.client.chat.completions.create(
            model="Ornith-1.0-9B",
            messages=[{
                "role": "system",
                "content": "You are a code reviewer. Check for bugs, security issues, edge cases, and adherence to requirements. Be thorough but constructive."
            }, {
                "role": "user",
                "content": f"Requirements:\n{requirements}\n\nCode to review:\n{code}"
            }],
            temperature=0.6, max_tokens=2048
        )
        return response.choices[0].message.content

    def solve(self, task: str):
        """Full multi-agent workflow."""
        # Phase 1: Architecture
        plan = self.architect(task)
        print(f"Plan created: {len(plan)} chars")

        # Phase 2: Implementation
        files = extract_file_list(plan)
        implementations = {}
        for file_path in files:
            code = self.implementer(plan, file_path)
            implementations[file_path] = code

        # Phase 3: Review
        for file_path, code in implementations.items():
            review = self.reviewer(code, task)
            if "ISSUE" in review or "BUG" in review:
                # Re-implement with review feedback
                implementations[file_path] = self.implementer(
                    f"{plan}\n\nReview feedback:\n{review}", file_path
                )

        return implementations
```

### 10.5 RAG Integration

Ornith works well with Retrieval-Augmented Generation (RAG) for code-related queries:

#### 10.5.1 Code RAG Pipeline

```python
from openai import OpenAI
import chromadb

# Setup vector store for code
chroma_client = chromadb.Client()
collection = chroma_client.create_collection("codebase")

def index_codebase(directory: str):
    """Index a codebase into the vector store."""
    import os
    for root, dirs, files in os.walk(directory):
        for file in files:
            if file.endswith(('.py', '.js', '.ts', '.go', '.rs')):
                path = os.path.join(root, file)
                with open(path) as f:
                    content = f.read()
                # Chunk by functions/classes
                chunks = chunk_code(content, path)
                for i, chunk in enumerate(chunks):
                    collection.add(
                        documents=[chunk],
                        ids=[f"{path}:{i}"],
                        metadatas=[{"path": path, "chunk": i}]
                    )

def query_with_context(question: str, n_results: int = 5) -> str:
    """Query Ornith with relevant code context."""
    # Retrieve relevant code
    results = collection.query(query_texts=[question], n_results=n_results)
    context = "\n\n".join([
        f"# File: {meta['path']}\n{doc}"
        for doc, meta in zip(results['documents'][0], results['metadatas'][0])
    ])

    # Query Ornith with context
    response = client.chat.completions.create(
        model="Ornith-1.0-9B",
        messages=[{
            "role": "system",
            "content": f"Answer questions about the codebase using this context:\n\n{context}"
        }, {
            "role": "user",
            "content": question
        }],
        temperature=0.6, max_tokens=2048
    )
    return response.choices[0].message.content
```

### 10.6 Real-World Demo Showcase

Community members have demonstrated Ornith in various impressive scenarios:

#### 10.6.1 SVG Generation

Ornith can generate clean SVG illustrations from natural language descriptions:

```python
response = client.chat.completions.create(
    model="Ornith-1.0-9B",
    messages=[{
        "role": "user",
        "content": "Generate an SVG illustration of a pelican. Use clean paths, a blue and white color scheme, and ensure it is well-proportioned."
    }],
    temperature=0.6, max_tokens=4096
)

svg_code = extract_code(response.choices[0].message.content)
with open("pelican.svg", "w") as f:
    f.write(svg_code)
```

#### 10.6.2 Interactive HTML/JS Simulations

Ornith generated a fully working animated chicken grill simulation with:
- Animated flame effects
- Rotating skewers
- Cooking stage progression (raw to golden to burnt)
- All in a single HTML/JS file

#### 10.6.3 Complex Bug Diagnosis

Ornith correctly diagnosed and fixed a subtle recursion issue in a Lisp-style list flattening function where the base case was incorrectly handling nested empty lists.

### 10.7 Workflow Design Patterns

#### 10.7.1 The Scaffold-Execute-Verify Pattern

```python
def scaffold_execute_verify(task: str):
    """The fundamental Ornith workflow pattern."""
    # Step 1: Ornith generates a scaffold (plan)
    scaffold = generate_scaffold(task)

    # Step 2: Execute the scaffold
    results = execute_scaffold(scaffold)

    # Step 3: Verify results
    verified = verify_results(results, task)

    if not verified:
        # Self-scaffolding: generate a new scaffold informed by failure
        new_scaffold = generate_scaffold(
            task + f"\n\nPrevious attempt failed: {results['error']}"
        )
        results = execute_scaffold(new_scaffold)

    return results
```

#### 10.7.2 The Progressive Deepening Pattern

```python
def progressive_deepening(task: str, depth_limit: int = 3):
    """Start simple, add complexity only when needed."""
    for depth in range(1, depth_limit + 1):
        prompt = f"""Solve this task at complexity level {depth}/{depth_limit}.
Level 1: Simple direct solution
Level 2: Handle edge cases and errors
Level 3: Optimize for production (logging, typing, docs)

Task: {task}"""

        response = generate(prompt)
        result = test(response)

        if result.passes_all_tests:
            return response  # Simple solution was sufficient

    return response  # Return best attempt
```

#### 10.7.3 The Critic Loop Pattern

```python
def critic_loop(task: str, max_rounds: int = 3):
    """Generate, critique, refine."""
    solution = generate_initial(task)

    for round_num in range(max_rounds):
        # Critique
        critique = client.chat.completions.create(
            model="Ornith-1.0-9B",
            messages=[{
                "role": "system",
                "content": "You are a harsh but fair code critic. Find issues."
            }, {
                "role": "user",
                "content": f"Critique this solution:\n{solution}"
            }],
            temperature=0.6
        ).choices[0].message.content

        if "no issues" in critique.lower() or "looks good" in critique.lower():
            break

        # Refine based on critique
        solution = client.chat.completions.create(
            model="Ornith-1.0-9B",
            messages=[{
                "role": "user",
                "content": f"Improve this code based on feedback:\n\nCode:\n{solution}\n\nFeedback:\n{critique}"
            }],
            temperature=0.6
        ).choices[0].message.content

    return solution
```

### 10.8 Building Private, Offline Agent Systems

One of Ornith's strongest selling points is enabling fully private, offline agent systems:

```python
class PrivateAgentSystem:
    """A fully private coding agent that never sends data externally."""

    def __init__(self, model_path: str):
        # Everything runs locally
        self.client = OpenAI(
            base_url="http://localhost:8000/v1",
            api_key="EMPTY"
        )
        self.workspace = "/home/user/workspace"
        self.history = []

    def process_task(self, task: str) -> dict:
        """Process a task with complete privacy."""
        # No data leaves the machine
        # No API keys needed
        # No rate limits
        # No cost per token

        self.history.append({"role": "user", "content": task})
        response = self.client.chat.completions.create(
            model="Ornith-1.0-9B",
            messages=self.history,
            temperature=0.6, max_tokens=4096
        )

        result = response.choices[0].message.content
        self.history.append({"role": "assistant", "content": result})

        return {"response": result, "tokens_used": response.usage.total_tokens}
```

### 10.9 Implementing a Complete Coding Agent

This section provides a complete, production-ready implementation of a coding agent using Ornith:

```python
import os
import json
import subprocess
from dataclasses import dataclass, field
from typing import Optional
from openai import OpenAI


@dataclass
class AgentState:
    """Tracks the state of the coding agent."""
    task: str
    iteration: int = 0
    max_iterations: int = 15
    files_read: list = field(default_factory=list)
    files_modified: list = field(default_factory=list)
    tests_run: int = 0
    tests_passed: bool = False
    complete: bool = False
    error: Optional[str] = None


class OrnithCodingAgent:
    """A complete coding agent powered by Ornith-1.0."""

    def __init__(self, workspace: str, model: str = "Ornith-1.0-9B"):
        self.workspace = workspace
        self.model = model
        self.client = OpenAI(base_url="http://localhost:8000/v1", api_key="EMPTY")
        self.tools = self._define_tools()

    def _define_tools(self):
        return [
            {
                "type": "function",
                "function": {
                    "name": "read_file",
                    "description": "Read contents of a file in the workspace",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string", "description": "Relative path from workspace root"}
                        },
                        "required": ["path"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "write_file",
                    "description": "Write content to a file (creates if not exists)",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string"},
                            "content": {"type": "string"}
                        },
                        "required": ["path", "content"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "run_command",
                    "description": "Run a shell command in the workspace",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "command": {"type": "string", "description": "Shell command to execute"}
                        },
                        "required": ["command"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "list_files",
                    "description": "List files in a directory",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string", "description": "Directory path (default: workspace root)"}
                        }
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "task_complete",
                    "description": "Mark the task as complete with a summary",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "summary": {"type": "string", "description": "Summary of changes made"}
                        },
                        "required": ["summary"]
                    }
                }
            }
        ]

    def _execute_tool(self, name: str, args: dict, state: AgentState) -> str:
        """Execute a tool call and return the result."""
        if name == "read_file":
            path = os.path.join(self.workspace, args["path"])
            try:
                with open(path) as f:
                    content = f.read()
                state.files_read.append(args["path"])
                return content[:10000]  # Limit output size
            except FileNotFoundError:
                return f"Error: File not found: {args['path']}"

        elif name == "write_file":
            path = os.path.join(self.workspace, args["path"])
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, 'w') as f:
                f.write(args["content"])
            state.files_modified.append(args["path"])
            return f"Written to {args['path']}"

        elif name == "run_command":
            try:
                result = subprocess.run(
                    args["command"], shell=True, capture_output=True,
                    text=True, timeout=30, cwd=self.workspace
                )
                output = result.stdout + result.stderr
                if "pytest" in args["command"] or "test" in args["command"]:
                    state.tests_run += 1
                    state.tests_passed = result.returncode == 0
                return output[:5000]
            except subprocess.TimeoutExpired:
                return "Error: Command timed out (30s limit)"

        elif name == "list_files":
            path = os.path.join(self.workspace, args.get("path", ""))
            try:
                files = os.listdir(path)
                return "\n".join(sorted(files))
            except FileNotFoundError:
                return "Error: Directory not found"

        elif name == "task_complete":
            state.complete = True
            return args["summary"]

        return f"Unknown tool: {name}"

    def solve(self, task: str) -> AgentState:
        """Solve a coding task using the full agent loop."""
        state = AgentState(task=task)

        messages = [{
            "role": "system",
            "content": f"""You are an expert coding agent. Solve the given task by:
1. Understanding the codebase (list and read relevant files)
2. Planning your approach
3. Implementing changes
4. Running tests to verify
5. Calling task_complete when done

Workspace: {self.workspace}
Be methodical and verify your changes work before marking complete."""
        }, {
            "role": "user",
            "content": task
        }]

        while not state.complete and state.iteration < state.max_iterations:
            state.iteration += 1

            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                tools=self.tools,
                tool_choice="auto",
                temperature=0.6,
                max_tokens=4096
            )

            assistant_msg = response.choices[0].message
            messages.append(assistant_msg)

            if not assistant_msg.tool_calls:
                # Model responded with text only
                if state.tests_passed:
                    state.complete = True
                break

            for tool_call in assistant_msg.tool_calls:
                args = json.loads(tool_call.function.arguments)
                result = self._execute_tool(tool_call.function.name, args, state)

                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": result
                })

        return state


# Usage example
agent = OrnithCodingAgent(workspace="/path/to/project")
result = agent.solve("Fix the failing tests in tests/test_auth.py")
print(f"Completed: {result.complete}")
print(f"Iterations: {result.iteration}")
print(f"Files modified: {result.files_modified}")
print(f"Tests passed: {result.tests_passed}")
```

### 10.10 Monitoring and Observability

For production agent deployments, monitoring is essential:

```python
import time
import logging
from dataclasses import dataclass

logger = logging.getLogger("ornith-agent")


@dataclass
class AgentMetrics:
    """Metrics collected during agent execution."""
    task_id: str
    start_time: float
    end_time: float = 0
    total_tokens: int = 0
    tool_calls: int = 0
    iterations: int = 0
    success: bool = False
    error: str = ""

    @property
    def duration_seconds(self):
        return self.end_time - self.start_time

    @property
    def tokens_per_second(self):
        if self.duration_seconds > 0:
            return self.total_tokens / self.duration_seconds
        return 0


class MonitoredAgent:
    """Agent wrapper that collects metrics and logs execution."""

    def __init__(self, agent: OrnithCodingAgent):
        self.agent = agent
        self.metrics_history: list[AgentMetrics] = []

    def solve_with_monitoring(self, task: str, task_id: str = "") -> tuple:
        metrics = AgentMetrics(
            task_id=task_id or str(time.time()),
            start_time=time.time()
        )

        logger.info(f"Starting task {metrics.task_id}: {task[:100]}")

        try:
            state = self.agent.solve(task)
            metrics.success = state.complete and state.tests_passed
            metrics.iterations = state.iteration
            metrics.tool_calls = len(state.files_read) + len(state.files_modified) + state.tests_run
        except Exception as e:
            metrics.error = str(e)
            logger.error(f"Task {metrics.task_id} failed: {e}")
            state = None

        metrics.end_time = time.time()
        self.metrics_history.append(metrics)

        logger.info(
            f"Task {metrics.task_id} completed: "
            f"success={metrics.success}, "
            f"duration={metrics.duration_seconds:.1f}s, "
            f"iterations={metrics.iterations}"
        )

        return state, metrics

    def get_summary(self) -> dict:
        """Get summary statistics across all tasks."""
        if not self.metrics_history:
            return {}

        successes = [m for m in self.metrics_history if m.success]
        return {
            "total_tasks": len(self.metrics_history),
            "success_rate": len(successes) / len(self.metrics_history),
            "avg_duration": sum(m.duration_seconds for m in self.metrics_history) / len(self.metrics_history),
            "avg_iterations": sum(m.iterations for m in self.metrics_history) / len(self.metrics_history),
            "total_tool_calls": sum(m.tool_calls for m in self.metrics_history),
        }
```

---



## Chapter 11: Advanced Topics

### 11.1 Overview

This chapter covers advanced topics for experienced practitioners: fine-tuning Ornith for specific domains, quantization trade-offs, memory management for long contexts, prefix caching strategies, and hybrid architectures that combine Ornith with other models.

### 11.2 Fine-Tuning with Unsloth

While Ornith is highly capable out of the box, fine-tuning can further specialize it for your specific codebase, coding style, or domain.

#### 11.2.1 When to Fine-Tune

Fine-tuning is appropriate when:
- You have a large proprietary codebase with specific conventions
- Your domain uses specialized terminology or APIs
- You want to optimize for a specific task type (e.g., only bug fixes, only migrations)
- You need the model to follow specific output formats consistently

Fine-tuning is NOT appropriate when:
- You can achieve results with good prompting
- Your training data is small (<100 examples)
- You need the model to remain general-purpose

#### 11.2.2 LoRA Fine-Tuning Setup

```python
from unsloth import FastLanguageModel
from datasets import Dataset
from trl import SFTTrainer
from transformers import TrainingArguments

# Load model with 4-bit quantization for training efficiency
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="deepreinforce-ai/Ornith-1.0-9B",
    max_seq_length=8192,
    load_in_4bit=True,
)

# Apply LoRA adapters
model = FastLanguageModel.get_peft_model(
    model,
    r=16,                # LoRA rank (higher = more capacity, more memory)
    target_modules=[     # Which layers to adapt
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj"
    ],
    lora_alpha=16,       # LoRA scaling factor
    lora_dropout=0,      # Dropout (0 is fine for most cases)
    bias="none",
    use_gradient_checkpointing="unsloth",  # Memory efficient
)
```

#### 11.2.3 Preparing Training Data

```python
# Format: list of conversations
training_data = [
    {
        "conversations": [
            {"role": "system", "content": "You are a coding assistant for our Django project."},
            {"role": "user", "content": "Add pagination to the user list API endpoint."},
            {"role": "assistant", "content": "<think>\nI need to add pagination...\n</think>\n\n```python\n# Implementation...\n```"}
        ]
    },
    # ... more examples
]

# Convert to dataset
dataset = Dataset.from_list(training_data)

def format_conversation(example):
    """Format conversation for training."""
    text = tokenizer.apply_chat_template(
        example["conversations"],
        tokenize=False,
        add_generation_prompt=False
    )
    return {"text": text}

dataset = dataset.map(format_conversation)
```

#### 11.2.4 Training

```python
trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    train_dataset=dataset,
    dataset_text_field="text",
    max_seq_length=8192,
    args=TrainingArguments(
        per_device_train_batch_size=2,
        gradient_accumulation_steps=4,
        warmup_steps=10,
        num_train_epochs=3,
        learning_rate=2e-4,
        fp16=True,
        logging_steps=10,
        output_dir="ornith-finetuned",
        save_strategy="epoch",
    ),
)

trainer.train()

# Save the fine-tuned model
model.save_pretrained("ornith-finetuned-final")
tokenizer.save_pretrained("ornith-finetuned-final")
```

#### 11.2.5 Merging LoRA Weights

```python
# Merge LoRA weights back into base model for faster inference
model = model.merge_and_unload()
model.save_pretrained("ornith-finetuned-merged")
tokenizer.save_pretrained("ornith-finetuned-merged")

# Export to GGUF for local deployment
model.save_pretrained_gguf(
    "ornith-finetuned-gguf",
    tokenizer,
    quantization_method="q5_k_m"
)
```

### 11.3 Quantization Trade-offs

#### 11.3.1 Quantization Methods Compared

| Method | Bits | Size (9B) | Quality Impact | Best For |
|--------|------|-----------|----------------|----------|
| bf16 | 16 | 19 GB | None (reference) | Maximum quality |
| FP8 (E4M3) | 8 | ~10 GB | Negligible | Production serving |
| GPTQ-Int8 | 8 | ~10 GB | Very small | GPU inference |
| AWQ-Int4 | 4 | ~5.5 GB | Moderate | Memory-constrained GPU |
| GGUF Q8_0 | 8 | ~10 GB | Very small | CPU + GPU hybrid |
| GGUF Q6_K | 6 | ~7.5 GB | Small | Balanced local use |
| GGUF Q5_K_M | 5 | ~6.5 GB | Moderate | Best quality/size ratio |
| GGUF Q4_K_M | 4 | ~5.6 GB | Noticeable | Maximum compression |
| GGUF Q3_K_M | 3 | ~4.5 GB | Significant | Extreme memory constraints |
| GGUF Q2_K | 2 | ~3.5 GB | Severe | Not recommended |

#### 11.3.2 Impact on Agentic Capabilities

Quantization affects different capabilities differently:

- **Code generation quality**: Degrades gradually; Q5_K_M still produces correct code in most cases
- **Tool calling accuracy**: More sensitive to quantization; JSON format compliance may degrade at Q4 and below
- **Reasoning trace quality**: Moderately affected; reasoning may become less coherent at low bit widths
- **Long-context performance**: Combined effect with quantization can be significant

**Recommendation**: For agentic use cases requiring tool calling, use Q5_K_M or higher. For code generation without tool calling, Q4_K_M is acceptable.

#### 11.3.3 Benchmark Impact

Based on community testing of the 9B model:

| Quantization | SWE-Bench Verified (approx.) | Terminal-Bench (approx.) |
|-------------|------------------------------|--------------------------|
| bf16 | 69.4 | 43.1 |
| FP8 | ~69.0 | ~42.8 |
| Q8_0 | ~68.5 | ~42.5 |
| Q5_K_M | ~67.0 | ~41.0 |
| Q4_K_M | ~65.0 | ~39.5 |

### 11.4 Memory Management for Long Contexts

#### 11.4.1 KV Cache Memory Estimation

The KV cache grows linearly with sequence length. For planning purposes:

$$\text{KV Cache (bytes)} = 2 \times L \times H \times D \times S \times \text{dtype\_size}$$

Where:
- $L$ = number of layers
- $H$ = number of KV heads
- $D$ = head dimension
- $S$ = sequence length
- Factor of 2 = one for K, one for V
- dtype_size = 2 bytes for fp16/bf16, 1 byte for fp8

For Ornith-9B (40 layers, 8 KV heads, 128 head dim) at full 262K context:
$$2 \times 40 \times 8 \times 128 \times 262144 \times 2 = ~34 \text{ GB}$$

This explains why the 9B model at full precision with full context needs 19GB (weights) + 34GB (KV cache) = 53GB+ minimum.

#### 11.4.2 Strategies for Long Context

```python
# Strategy 1: Chunked processing
def process_large_codebase(files: list[str], question: str):
    """Process a large codebase in chunks."""
    # First pass: summarize each file
    summaries = []
    for file_content in files:
        summary = summarize(file_content)
        summaries.append(summary)

    # Second pass: answer using summaries + relevant full files
    relevant_indices = find_relevant(summaries, question)
    context = "\n\n".join([files[i] for i in relevant_indices[:5]])

    return answer_with_context(context, question)


# Strategy 2: Sliding window with overlap
def sliding_window_analysis(content: str, window_size: int = 50000, overlap: int = 5000):
    """Analyze long content with overlapping windows."""
    results = []
    for start in range(0, len(content), window_size - overlap):
        window = content[start:start + window_size]
        analysis = analyze_chunk(window)
        results.append(analysis)
    return merge_results(results)
```

#### 11.4.3 Dynamic Context Allocation

```python
# In vLLM, use automatic prefix caching to share context across requests
# This is especially valuable when multiple requests share the same codebase context

# Technique: Put shared context (codebase summary, tool definitions) at the beginning
# of every request. vLLM will cache this prefix and reuse it.

def create_request_with_shared_prefix(user_query: str, shared_context: str):
    return [
        {"role": "system", "content": shared_context},  # Cached across requests
        {"role": "user", "content": user_query}          # Unique per request
    ]
```

### 11.5 Prefix Caching Strategies

#### 11.5.1 System Prompt Caching

The most common pattern: all requests share the same system prompt with tool definitions.

```python
# This ~2000 token system prompt gets cached after the first request
SHARED_SYSTEM_PROMPT = """You are a coding agent with access to the following tools:
[... detailed tool definitions ...]
[... workflow instructions ...]
[... coding conventions ...]
"""

# Subsequent requests with the same system prompt get instant prefix hits
```

#### 11.5.2 Codebase Context Caching

For agents working on a specific project, include the project structure and key files in the system prompt:

```python
# Generate a project context that changes infrequently
project_context = generate_project_summary(project_dir)

# Include it in every request - gets cached
SYSTEM_PROMPT = f"""You are working on a Python web application.

Project structure:
{project_context}

Key conventions:
- Use type hints everywhere
- Follow PEP 8
- Write docstrings for public functions
"""
```

### 11.6 Hybrid Setups

#### 11.6.1 Small Model for Scaffolding, Large Model for Execution

```python
# Use Ornith-9B (fast, local) for scaffold generation
# Use Ornith-397B (or external API) for complex execution

def hybrid_workflow(task: str):
    # Fast local model generates the plan
    scaffold = local_client.chat.completions.create(
        model="Ornith-1.0-9B",
        messages=[{"role": "user", "content": f"Plan a solution for: {task}"}],
        temperature=0.6, max_tokens=1024
    ).choices[0].message.content

    # Powerful model executes the plan
    solution = powerful_client.chat.completions.create(
        model="Ornith-1.0-397B",
        messages=[{
            "role": "system",
            "content": f"Execute this plan:\n{scaffold}"
        }, {
            "role": "user",
            "content": task
        }],
        temperature=0.6, max_tokens=4096
    ).choices[0].message.content

    return solution
```

#### 11.6.2 Ornith for Generation, Stronger Model for Verification

```python
def generate_and_verify(task: str):
    """Use Ornith for generation, a stronger model for verification."""
    # Generate with Ornith (cost-effective, private)
    solution = generate_with_ornith(task)

    # Verify with a stronger model (when quality is critical)
    verification = verify_with_frontier_model(solution, task)

    if verification["approved"]:
        return solution
    else:
        # Regenerate with feedback
        return generate_with_ornith(
            task + f"\n\nPrevious attempt rejected: {verification['reason']}"
        )
```

#### 11.6.3 Multi-Model Routing

```python
def route_to_model(task: str) -> str:
    """Route tasks to appropriate model based on complexity."""
    complexity = estimate_complexity(task)

    if complexity == "simple":
        # Fast local model for simple tasks
        return call_model("Ornith-1.0-9B", task)
    elif complexity == "medium":
        # MoE model for moderate tasks
        return call_model("Ornith-1.0-35B", task)
    else:
        # Flagship for complex tasks
        return call_model("Ornith-1.0-397B", task)


def estimate_complexity(task: str) -> str:
    """Estimate task complexity for routing."""
    # Simple heuristics or use the 9B model to classify
    response = client.chat.completions.create(
        model="Ornith-1.0-9B",
        messages=[{
            "role": "user",
            "content": f"Rate this task complexity as 'simple', 'medium', or 'complex': {task}"
        }],
        temperature=0.1, max_tokens=10
    )
    return response.choices[0].message.content.strip().lower()
```

### 11.7 Speculative Decoding

For the larger Ornith models, speculative decoding can improve throughput by using a smaller model as a "draft" model:

```bash
# vLLM with speculative decoding
vllm serve deepreinforce-ai/Ornith-1.0-397B \
    --served-model-name Ornith-1.0-397B \
    --tensor-parallel-size 8 \
    --speculative-model deepreinforce-ai/Ornith-1.0-9B \
    --num-speculative-tokens 5 \
    --enable-prefix-caching
```

The 9B model proposes tokens, and the 397B model verifies them in parallel. This can provide 2-3x speedup on throughput for many workloads.

### 11.8 Continuous Learning Patterns

While you cannot directly update Ornith's weights at inference time, you can implement continuous learning through external memory:

```python
class ContinuousLearningAgent:
    """Agent that improves over time through external memory."""

    def __init__(self):
        self.successes = []  # Successful scaffolds/solutions
        self.failures = []   # Failed attempts with diagnostics
        self.patterns = {}   # Learned task-type patterns

    def solve(self, task: str) -> str:
        # Retrieve similar past successes
        similar = self.find_similar(task)
        context = self.format_examples(similar)

        response = client.chat.completions.create(
            model="Ornith-1.0-9B",
            messages=[{
                "role": "system",
                "content": f"Similar tasks you've solved before:\n{context}"
            }, {
                "role": "user",
                "content": task
            }],
            temperature=0.6, max_tokens=4096
        )

        solution = response.choices[0].message.content
        return solution

    def record_outcome(self, task: str, solution: str, success: bool):
        if success:
            self.successes.append({"task": task, "solution": solution})
        else:
            self.failures.append({"task": task, "solution": solution})
```

### 11.9 Production Monitoring and Alerting

For production deployments, comprehensive monitoring is essential:

#### 11.9.1 Key Metrics to Track

```python
# Prometheus-compatible metrics for Ornith serving
from prometheus_client import Counter, Histogram, Gauge

# Request metrics
requests_total = Counter('ornith_requests_total', 'Total requests', ['model', 'status'])
request_duration = Histogram('ornith_request_duration_seconds', 'Request duration')
tokens_generated = Counter('ornith_tokens_generated_total', 'Tokens generated')
active_requests = Gauge('ornith_active_requests', 'Currently active requests')

# Model health
gpu_memory_used = Gauge('ornith_gpu_memory_bytes', 'GPU memory usage')
kv_cache_usage = Gauge('ornith_kv_cache_percent', 'KV cache utilization')
queue_depth = Gauge('ornith_queue_depth', 'Pending requests in queue')
```

#### 11.9.2 Alerting Thresholds

| Metric | Warning | Critical | Action |
|--------|---------|----------|--------|
| GPU memory | >85% | >95% | Reduce max_model_len or add GPU |
| Request latency (p95) | >30s | >60s | Scale up or reduce context |
| Error rate | >1% | >5% | Investigate model/infra issues |
| Queue depth | >10 | >50 | Add serving instances |
| KV cache utilization | >80% | >95% | Reduce concurrent requests |

#### 11.9.3 Logging Best Practices

```python
import structlog
import time

logger = structlog.get_logger()

def log_request(request_id: str, messages: list, response, duration: float):
    """Structured logging for audit and debugging."""
    logger.info(
        "ornith_request",
        request_id=request_id,
        model=response.model,
        prompt_tokens=response.usage.prompt_tokens,
        completion_tokens=response.usage.completion_tokens,
        duration_ms=duration * 1000,
        finish_reason=response.choices[0].finish_reason,
        has_tool_calls=bool(response.choices[0].message.tool_calls),
        has_reasoning=bool(getattr(response.choices[0].message, 'reasoning_content', None)),
    )
```

### 11.10 A/B Testing Model Variants

When evaluating whether to upgrade models or change configurations:

```python
import random
import hashlib

class ModelRouter:
    """A/B test different model configurations."""

    def __init__(self, configs: dict[str, dict], weights: dict[str, float]):
        """
        configs: {"control": {...}, "treatment": {...}}
        weights: {"control": 0.5, "treatment": 0.5}
        """
        self.configs = configs
        self.weights = weights

    def route(self, request_id: str) -> str:
        """Deterministically route a request to a variant."""
        # Use hash for deterministic, reproducible routing
        hash_val = int(hashlib.md5(request_id.encode()).hexdigest(), 16)
        normalized = (hash_val % 1000) / 1000.0

        cumulative = 0
        for variant, weight in self.weights.items():
            cumulative += weight
            if normalized < cumulative:
                return variant

        return list(self.configs.keys())[-1]

    def get_config(self, request_id: str) -> dict:
        variant = self.route(request_id)
        return self.configs[variant]


# Example: Compare Q5 vs Q8 quantization
router = ModelRouter(
    configs={
        "q5": {"model": "Ornith-1.0-9B-Q5", "temperature": 0.6},
        "q8": {"model": "Ornith-1.0-9B-Q8", "temperature": 0.6},
    },
    weights={"q5": 0.5, "q8": 0.5}
)
```

### 11.11 Custom Sampling Strategies

For advanced use cases, custom sampling strategies can improve results:

#### 11.11.1 Best-of-N Sampling

Generate multiple responses and select the best one:

```python
async def best_of_n(client, messages: list, n: int = 5, selector="longest"):
    """Generate N responses and select the best."""
    responses = []
    for _ in range(n):
        response = await client.chat.completions.create(
            model="Ornith-1.0-9B",
            messages=messages,
            temperature=0.8,  # Higher temp for diversity
            max_tokens=2048
        )
        responses.append(response.choices[0].message.content)

    if selector == "longest":
        return max(responses, key=len)
    elif selector == "shortest":
        return min(responses, key=len)
    elif selector == "majority":
        # Return the most common answer (for deterministic tasks)
        from collections import Counter
        return Counter(responses).most_common(1)[0][0]

    return responses[0]
```

#### 11.11.2 Temperature Scheduling

Adjust temperature based on the phase of generation:

```python
def generate_with_schedule(client, messages, phases):
    """Generate with different temperatures for different phases.

    phases = [
        {"max_tokens": 500, "temperature": 0.3},  # Planning (low temp)
        {"max_tokens": 2000, "temperature": 0.6}, # Implementation
        {"max_tokens": 500, "temperature": 0.2},  # Verification (very precise)
    ]
    """
    full_response = ""
    current_messages = messages.copy()

    for phase in phases:
        response = client.chat.completions.create(
            model="Ornith-1.0-9B",
            messages=current_messages,
            temperature=phase["temperature"],
            max_tokens=phase["max_tokens"]
        )
        content = response.choices[0].message.content
        full_response += content

        # Add to conversation for next phase
        current_messages.append({"role": "assistant", "content": content})
        current_messages.append({"role": "user", "content": "Continue."})

    return full_response
```

### 11.12 Embedding and Retrieval with Ornith

While Ornith is primarily a generative model, it can be used in retrieval-augmented setups:

```python
# Use a separate embedding model for retrieval
# Ornith handles generation based on retrieved context

from sentence_transformers import SentenceTransformer
import numpy as np

class CodeRAG:
    """Retrieval-Augmented Generation for code understanding."""

    def __init__(self, embedding_model="all-MiniLM-L6-v2"):
        self.embedder = SentenceTransformer(embedding_model)
        self.documents = []
        self.embeddings = None
        self.client = OpenAI(base_url="http://localhost:8000/v1", api_key="EMPTY")

    def index(self, code_chunks: list[dict]):
        """Index code chunks for retrieval.
        Each chunk: {"content": str, "path": str, "type": str}
        """
        self.documents = code_chunks
        texts = [f"{c['path']}: {c['content'][:500]}" for c in code_chunks]
        self.embeddings = self.embedder.encode(texts, normalize_embeddings=True)

    def retrieve(self, query: str, top_k: int = 5) -> list[dict]:
        """Retrieve most relevant code chunks."""
        query_embedding = self.embedder.encode([query], normalize_embeddings=True)
        similarities = np.dot(self.embeddings, query_embedding.T).flatten()
        top_indices = np.argsort(similarities)[-top_k:][::-1]
        return [self.documents[i] for i in top_indices]

    def answer(self, question: str) -> str:
        """Answer a question using retrieved context."""
        relevant = self.retrieve(question)
        context = "\n\n".join([
            f"### {doc['path']} ({doc['type']})\n```\n{doc['content']}\n```"
            for doc in relevant
        ])

        response = self.client.chat.completions.create(
            model="Ornith-1.0-9B",
            messages=[{
                "role": "system",
                "content": f"Answer questions about code using this context:\n\n{context}"
            }, {
                "role": "user",
                "content": question
            }],
            temperature=0.6, max_tokens=2048
        )
        return response.choices[0].message.content
```

---



## Chapter 12: Limitations, Community Feedback, and Future Directions

### 12.1 Current Limitations

While Ornith-1.0 represents a significant advance in open-source agentic coding models, it has important limitations that users should understand.

#### 12.1.1 Coding-Focused, Not General-Purpose

Ornith is primarily optimized for agentic coding tasks. It is not designed as a general-purpose chat model, creative writing assistant, or knowledge retrieval system. While it can handle general questions thanks to its strong base models, its training specifically optimizes for:
- Code generation and modification
- Tool use and multi-step reasoning
- Software engineering workflows
- Debugging and testing

For general-purpose tasks (creative writing, summarization, analysis of non-code content), other models may perform better.

#### 12.1.2 Long Chain-of-Thought Overhead

Ornith's reasoning traces, while valuable for transparency, create overhead:
- **Latency**: The model often generates extensive reasoning before producing output, increasing time-to-first-useful-token
- **Token consumption**: Reasoning traces consume context window space, leaving less room for actual content
- **Cost**: More tokens generated means more compute consumed

For simple tasks where reasoning is unnecessary, this overhead can feel excessive. Users may want to configure shorter max_tokens for straightforward queries.

#### 12.1.3 Memory Requirements

Even the smallest model (9B) requires meaningful resources:
- Full precision 9B with long context can use 50GB+ VRAM
- Quantized models trade quality for accessibility
- The 397B model requires enterprise-grade infrastructure

This limits deployment in truly edge scenarios (mobile, embedded devices, low-power systems).

#### 12.1.4 No Multimodal Capabilities

Ornith-1.0 is text-only. It cannot:
- Process images or screenshots
- Understand UI layouts visually
- Read diagrams or charts
- Generate images

For workflows requiring visual understanding (e.g., "fix the CSS based on this screenshot"), Ornith must be paired with a multimodal model.

#### 12.1.5 Recency of Release

As of June 2026, Ornith is very new. This means:
- Limited production deployment experience in the community
- Best practices are still emerging
- Edge cases and failure modes are being discovered
- Ecosystem integration is still developing

### 12.2 Community Feedback and Early Adoption

#### 12.2.1 Positive Reception

The community response to Ornith has been overwhelmingly positive:

- **"Game-changer for local coding agents"**: The 9B GGUF model running on consumer hardware provides unprecedented private, offline agentic capability.
- **"Self-scaffolding is the real deal"**: Users report that Ornith adapts to novel task types better than models requiring hand-crafted prompts.
- **"Finally, an open-source model that competes with Claude"**: The 397B's benchmark results validate that open models can match proprietary performance.
- **"Perfect for private/enterprise use"**: No data leaves the network, no API costs, no rate limits.

#### 12.2.2 Common Criticisms

- **Verbose reasoning**: Some users find the detailed thinking traces excessive for simple tasks.
- **Memory hungry**: The KV cache for long contexts surprises users who only account for model weight size.
- **Inconsistent tool calling at low quantization**: Tool call JSON formatting can degrade at Q4 and below.
- **Limited non-coding knowledge**: Users attempting to use Ornith for general knowledge tasks find it less capable than general-purpose models of similar size.

#### 12.2.3 Popular Use Cases Emerging

Based on early community adoption:

1. **Private local coding assistant**: The most popular use case - developers running Ornith on their workstation for zero-cost, zero-latency, fully private code assistance.

2. **CI/CD integration**: Teams integrating Ornith into their pipelines for automated code review, test generation, and bug detection.

3. **Research tool**: ML researchers using Ornith to study self-scaffolding behaviors and develop new RL training techniques.

4. **Education**: Programming instructors using Ornith as a teaching assistant that can explain its reasoning process.

5. **Enterprise automation**: Companies deploying Ornith internally for large-scale code migration, refactoring, and documentation tasks.

### 12.3 Known Issues and Workarounds

#### 12.3.1 Excessive Reasoning for Simple Tasks

**Issue**: Ornith sometimes generates very long thinking traces for simple questions.

**Workaround**: Set lower `max_tokens` and/or add to system prompt: "Be concise. Only reason about complex problems."

#### 12.3.2 Tool Call Format Errors at Low Quantization

**Issue**: At Q4_K_M and below, tool call JSON may occasionally be malformed.

**Workaround**: Use Q5_K_M or higher for tool-calling workloads. Alternatively, implement a JSON repair layer that fixes common formatting issues.

#### 12.3.3 Context Window Fragmentation

**Issue**: Very long conversations may cause the model to "forget" earlier context.

**Workaround**: Implement conversation summarization and context management as described in Chapter 9.

### 12.4 Comparison to Alternatives

#### 12.4.1 vs. Claude (Anthropic)

| Dimension | Ornith-1.0 | Claude Opus 4.7/4.8 |
|-----------|-----------|---------------------|
| License | MIT (open) | Proprietary |
| Deployment | Local/self-hosted | API only |
| Privacy | Complete (local) | Data sent to Anthropic |
| Cost | Hardware only | Per-token pricing |
| Raw performance (397B) | Competitive | Slightly ahead (4.8) |
| General capabilities | Coding-focused | General-purpose |
| Multimodal | No | Yes (vision) |
| Context window | 262K | 200K |

#### 12.4.2 vs. DeepSeek-V4-Pro

| Dimension | Ornith-1.0 | DeepSeek-V4-Pro |
|-----------|-----------|-----------------|
| Architecture | Self-scaffolding MoE | Dense/MoE |
| Training method | Two-stage self-scaffolding RL | RL (single-stage) |
| Open source | Yes (MIT) | Partially open |
| Agentic focus | Yes (primary) | General + coding |
| Unique capability | Self-scaffolding | Extended thinking |

#### 12.4.3 vs. Laguna M.1/XS.2

Laguna represents another MoE approach to agentic coding:
- Similar MoE architecture philosophy
- Different training methodology (not self-scaffolding)
- Competing benchmark results
- Both MIT licensed

### 12.5 Future Directions

Based on the trajectory of self-scaffolding research and the broader field:

#### 12.5.1 Expected Near-Term Developments

- **Ornith 1.1 or 2.0**: Improved base models, expanded training data, better tool calling
- **Multimodal extension**: Adding vision capabilities for UI understanding
- **Smaller models**: A 3B or 4B variant for true edge deployment
- **Longer context**: Potential extension to 1M+ tokens with improved attention mechanisms
- **Domain-specific fine-tuned variants**: Official models for specific languages/frameworks

#### 12.5.2 Research Directions

- **Cross-task scaffold transfer**: Using scaffolds learned for one task type to bootstrap performance on related task types
- **Meta-scaffold learning**: Learning scaffolds that generate scaffolds (hierarchical scaffolding)
- **Multi-agent self-scaffolding**: Extending the paradigm to teams of agents that evolve coordinated strategies
- **Safety verification**: Formal methods for verifying that self-scaffolding cannot circumvent safety boundaries
- **Efficiency improvements**: Reducing the compute cost of the two-stage RL training

#### 12.5.3 Ecosystem Growth

The open-source nature of Ornith is likely to drive:
- Community-created fine-tuned variants for specific domains
- New agent frameworks optimized for self-scaffolding models
- Research papers building on the self-scaffolding methodology
- Integration into popular IDEs and development tools
- Enterprise deployment tooling and best practices

### 12.6 Ethical Considerations

#### 12.6.1 Responsible Use

As with any powerful AI coding tool, responsible use of Ornith requires:
- Human review of generated code before deployment to production
- Understanding that the model can generate incorrect, insecure, or biased code
- Not using the model to generate malicious software or exploit vulnerabilities
- Acknowledging AI-generated code in contexts where attribution matters

#### 12.6.2 Dual-Use Concerns

Ornith's self-scaffolding capability, while designed for legitimate software engineering, could potentially be misused:
- Autonomous exploitation of vulnerabilities
- Rapid generation of polymorphic malware
- Automated social engineering code

The three-layer defense system mitigates these risks during training, but deployed models need additional safeguards at the application layer.

#### 12.6.3 Impact on Software Development

The increasing capability of AI coding agents raises broader questions:
- How will the role of software engineers evolve?
- What programming education should look like when AI can generate most routine code?
- How to maintain code quality and security when AI generates an increasing fraction of code?

These questions are not unique to Ornith but are sharpened by its open availability and strong performance.

### 12.7 Deployment Case Studies

#### 12.7.1 Case Study: Enterprise Code Migration

A mid-size software company used Ornith-35B internally to assist with a Python 2 to Python 3 migration across 200+ microservices:

- **Setup**: Ornith-35B deployed on 2x A100 GPUs internally, no data leaving the network
- **Workflow**: For each service, Ornith analyzed the codebase, identified Python 2-isms, proposed changes, and ran the test suite
- **Results**: 85% of services migrated with zero human intervention; remaining 15% needed manual review for complex cases
- **Time saved**: Estimated 6 months of developer time compressed to 2 weeks of GPU compute + human review

#### 12.7.2 Case Study: Automated Test Generation

A QA team deployed Ornith-9B on developer workstations to generate unit tests:

- **Setup**: GGUF Q5_K_M running locally on each developer's machine
- **Workflow**: Developer writes code, Ornith generates corresponding tests, developer reviews
- **Results**: Test coverage increased from 42% to 78% across the codebase
- **Key insight**: Ornith's self-scaffolding helped it design test strategies appropriate to each module's complexity level

#### 12.7.3 Case Study: Documentation Generation

An open-source project used Ornith-9B to generate API documentation:

- **Setup**: Local deployment, processing the entire codebase
- **Workflow**: For each public function/class, Ornith generates docstrings, usage examples, and type annotations
- **Results**: Complete API documentation for a 50K-line library generated in 4 hours
- **Quality**: After human review, 90% of generated documentation was accepted with minimal edits

### 12.8 Recommendations for Different User Profiles

#### For Individual Developers
- Start with Ornith-9B GGUF Q5_K_M on your local machine
- Use it as a private coding assistant with no API costs
- Integrate with your preferred editor/terminal workflow
- Gradually build trust by reviewing generated code carefully

#### For Small Teams (2-10 developers)
- Deploy Ornith-35B on a shared GPU server
- Set up a shared vLLM instance accessible to the team
- Build team-specific system prompts with your coding conventions
- Consider fine-tuning on your codebase after collecting feedback

#### For Enterprise Deployments
- Evaluate Ornith-397B for maximum quality on critical tasks
- Deploy behind your existing API gateway with authentication
- Implement logging and audit trails for compliance
- Start with non-critical tasks (documentation, tests) before moving to production code generation
- Consider hybrid setups: Ornith for routine tasks, human review for high-risk changes

#### For Researchers
- Use Ornith-397B as a baseline for agentic coding research
- The self-scaffolding methodology is fertile ground for extensions
- Benchmark your innovations against the full Ornith family
- Consider contributing improvements back to the community

### 12.9 Language-Specific Considerations

Ornith's performance varies across programming languages, reflecting both the base model's pretraining data distribution and the RL training task distribution:

#### 12.9.1 Python

Python is Ornith's strongest language, which is expected given that:
- SWE-Bench (the primary RL training signal) focuses heavily on Python
- The base models (Qwen 3.5) have extensive Python pretraining
- Python's dynamic nature and clear syntax make it amenable to LLM generation

**Best practices for Python with Ornith:**
- Always request type hints in your prompts for better code quality
- Ornith handles asyncio, generators, and decorators well
- Dataclasses and Pydantic models are generated accurately
- Complex metaclass usage may require multiple iterations

#### 12.9.2 JavaScript/TypeScript

Ornith performs well with JavaScript and TypeScript, particularly:
- React component generation
- Node.js backend code
- TypeScript type definitions
- Build tool configuration (webpack, vite, rollup)

**Tips:**
- Specify whether you want CommonJS or ESM syntax
- For TypeScript, explicitly request strict mode compliance
- JSX/TSX generation works well when React is mentioned in the context

#### 12.9.3 Go

Ornith handles Go effectively for:
- Standard library usage
- HTTP servers and clients
- Concurrency patterns (goroutines, channels)
- Error handling patterns

**Tips:**
- Ornith tends to use the correct Go error handling idiom (`if err != nil`)
- Struct tags and interface implementations are generally accurate
- Complex generics (Go 1.18+) may need more explicit instructions

#### 12.9.4 Rust

Ornith can generate Rust code, but with more variability:
- Standard patterns (Result/Option handling, iterators) work well
- Lifetime annotations may need correction
- Trait implementations are generally correct for common traits
- Unsafe code generation should be carefully reviewed

**Tips:**
- Provide explicit information about the borrow checker constraints you need
- For complex lifetime scenarios, break the problem into smaller functions
- Use clippy suggestions to refine generated Rust code

#### 12.9.5 Other Languages

| Language | Capability Level | Notes |
|----------|-----------------|-------|
| Java | Strong | Enterprise patterns, Spring Boot well-supported |
| C/C++ | Good | Memory management code needs careful review |
| Ruby | Good | Rails patterns well-known |
| PHP | Good | Laravel patterns work well |
| Swift | Moderate | iOS/macOS patterns work, newer features may vary |
| Kotlin | Good | Android and server-side both supported |
| Scala | Moderate | Functional patterns work, complex type-level programming is harder |
| Haskell | Limited | Basic patterns work, advanced type system usage is challenging |
| Elixir/Erlang | Limited | OTP patterns partially supported |
| Assembly | Very Limited | Only simple snippets, not recommended |

### 12.10 The Road Ahead for Self-Scaffolding

Self-scaffolding represents a paradigm shift in how AI models approach complex tasks. Looking beyond Ornith-1.0, several research directions are likely to bear fruit:

#### 12.10.1 Hierarchical Scaffolding

Current self-scaffolding generates a single-level scaffold for each task. Future work may explore multi-level hierarchies:
- **Strategic scaffold**: High-level approach selection (which algorithm family, which design pattern)
- **Tactical scaffold**: Mid-level execution plan (specific steps, tool ordering)
- **Operational scaffold**: Low-level code patterns (variable naming, error handling style)

This mirrors how human experts approach complex problems: first deciding the overall approach, then planning the implementation, then writing the actual code.

#### 12.10.2 Collaborative Scaffolding

In multi-agent systems, scaffolds could be negotiated between agents:
- Agent A proposes a scaffold
- Agent B critiques and refines it
- Agent C implements the agreed scaffold
- Agent D verifies the implementation against the scaffold

This division of labor could produce more robust solutions than any single agent working alone.

#### 12.10.3 Scaffold Libraries

Rather than generating scaffolds from scratch each time, future systems may maintain libraries of proven scaffolds that can be retrieved, adapted, and composed:
- **Retrieve**: Find similar past tasks and their successful scaffolds
- **Adapt**: Modify the retrieved scaffold for the current task
- **Compose**: Combine scaffolds from multiple similar tasks

This could dramatically reduce the cost of scaffold generation while maintaining adaptability.

#### 12.10.4 Transfer Learning for Scaffolds

Scaffolds learned for one domain could potentially transfer to related domains:
- Web development scaffolds informing mobile development
- Backend patterns informing frontend architecture decisions
- Testing scaffolds from one language informing testing in another

The degree to which scaffold strategies transfer between domains is an open research question with significant practical implications.

### 12.11 Final Thoughts

Ornith-1.0 represents more than just another language model release. It demonstrates a new paradigm for AI-assisted software engineering: one where the AI not only generates code but designs its own cognitive tools for approaching each unique problem.

The self-scaffolding innovation addresses a fundamental limitation of previous approaches: the reliance on fixed, hand-crafted orchestration logic. By learning to generate scaffolds as a first-class capability, Ornith achieves adaptability and robustness that fixed-harness models cannot match.

For the open-source community, Ornith provides a foundation for building private, efficient, and powerful coding agents. The MIT license, multiple model sizes, and comprehensive serving options ensure that this capability is accessible to individual developers, small teams, and large enterprises alike.

The journey from single-turn code completion to self-scaffolding agentic models has been remarkably fast. As the community builds on Ornith's foundations, we can expect even more capable, efficient, and reliable AI coding systems in the near future.

---



## Appendix A: Complete API Reference

### A.1 Chat Completions Endpoint

**Endpoint**: `POST /v1/chat/completions`

#### Request Body

```json
{
  "model": "Ornith-1.0-9B",
  "messages": [
    {"role": "system", "content": "System prompt"},
    {"role": "user", "content": "User message"},
    {"role": "assistant", "content": "Previous assistant response"},
    {"role": "tool", "tool_call_id": "call_123", "content": "Tool result"}
  ],
  "temperature": 0.6,
  "top_p": 0.95,
  "top_k": 20,
  "max_tokens": 2048,
  "stream": false,
  "tools": [...],
  "tool_choice": "auto",
  "response_format": {"type": "text"},
  "stop": ["\n\n---"],
  "presence_penalty": 0.0,
  "frequency_penalty": 0.0
}
```

#### Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| model | string | required | Model identifier |
| messages | array | required | Conversation history |
| temperature | float | 0.6 | Sampling temperature (0-2) |
| top_p | float | 0.95 | Nucleus sampling threshold |
| top_k | integer | 20 | Top-K sampling |
| max_tokens | integer | model-specific | Maximum tokens to generate |
| stream | boolean | false | Enable streaming |
| tools | array | null | Tool definitions |
| tool_choice | string/object | "auto" | Tool selection strategy |
| response_format | object | {"type": "text"} | Output format constraint |
| stop | string/array | null | Stop sequences |
| presence_penalty | float | 0.0 | Penalize repeated topics |
| frequency_penalty | float | 0.0 | Penalize repeated tokens |

#### Response Format

```json
{
  "id": "chatcmpl-abc123",
  "object": "chat.completion",
  "created": 1719360000,
  "model": "Ornith-1.0-9B",
  "choices": [
    {
      "index": 0,
      "message": {
        "role": "assistant",
        "content": "Response text",
        "reasoning_content": "Reasoning trace (if available)",
        "tool_calls": [
          {
            "id": "call_abc123",
            "type": "function",
            "function": {
              "name": "tool_name",
              "arguments": "{\"param\": \"value\"}"
            }
          }
        ]
      },
      "finish_reason": "stop"
    }
  ],
  "usage": {
    "prompt_tokens": 150,
    "completion_tokens": 500,
    "total_tokens": 650
  }
}
```

### A.2 Models Endpoint

**Endpoint**: `GET /v1/models`

Returns a list of available models on the server.

```json
{
  "object": "list",
  "data": [
    {
      "id": "Ornith-1.0-9B",
      "object": "model",
      "created": 1719360000,
      "owned_by": "deepreinforce-ai"
    }
  ]
}
```

### A.3 Tool Definition Schema

```json
{
  "type": "function",
  "function": {
    "name": "function_name",
    "description": "What the function does",
    "parameters": {
      "type": "object",
      "properties": {
        "param1": {
          "type": "string",
          "description": "Parameter description"
        },
        "param2": {
          "type": "integer",
          "description": "Another parameter",
          "enum": [1, 2, 3]
        }
      },
      "required": ["param1"]
    }
  }
}
```

### A.4 Streaming Response Format

When `stream: true`, the response is sent as Server-Sent Events (SSE):

```
data: {"id":"chatcmpl-abc","choices":[{"delta":{"role":"assistant"},"index":0}]}

data: {"id":"chatcmpl-abc","choices":[{"delta":{"content":"Hello"},"index":0}]}

data: {"id":"chatcmpl-abc","choices":[{"delta":{"content":" world"},"index":0}]}

data: {"id":"chatcmpl-abc","choices":[{"delta":{},"finish_reason":"stop","index":0}]}

data: [DONE]
```

### A.5 Error Responses

```json
{
  "error": {
    "message": "Error description",
    "type": "invalid_request_error",
    "code": "context_length_exceeded"
  }
}
```

Common error codes:
- `context_length_exceeded`: Input + max_tokens exceeds model's context window
- `model_not_found`: Requested model is not loaded
- `invalid_request_error`: Malformed request body
- `rate_limit_exceeded`: Too many concurrent requests (server-dependent)

### A.6 Advanced API Features

#### A.6.1 JSON Mode

Force the model to output valid JSON:

```python
response = client.chat.completions.create(
    model="Ornith-1.0-9B",
    messages=[{
        "role": "user",
        "content": "List 5 Python sorting algorithms as JSON with name, complexity, and stable fields"
    }],
    response_format={"type": "json_object"},
    temperature=0.6
)

import json
data = json.loads(response.choices[0].message.content)
```

#### A.6.2 Stop Sequences

Control where generation terminates:

```python
response = client.chat.completions.create(
    model="Ornith-1.0-9B",
    messages=[{"role": "user", "content": "Write a haiku about coding"}],
    stop=["\n\n", "---"],  # Stop at double newline or separator
    temperature=0.6
)
```

#### A.6.3 Logprobs (When Available)

Request token-level probabilities for analysis:

```python
response = client.chat.completions.create(
    model="Ornith-1.0-9B",
    messages=[{"role": "user", "content": "What is 2+2?"}],
    logprobs=True,
    top_logprobs=5,
    temperature=0.6
)

# Analyze confidence
for token_logprob in response.choices[0].logprobs.content:
    print(f"Token: {token_logprob.token}, LogProb: {token_logprob.logprob:.3f}")
```

#### A.6.4 Multiple Completions

Generate multiple completions in one request:

```python
response = client.chat.completions.create(
    model="Ornith-1.0-9B",
    messages=[{"role": "user", "content": "Write a function name for URL validation"}],
    n=3,  # Generate 3 completions
    temperature=0.8,
    max_tokens=50
)

for choice in response.choices:
    print(f"Option {choice.index}: {choice.message.content}")
```

### A.7 Reasoning Content API

When the serving engine supports reasoning trace extraction, responses include additional fields:

```python
response = client.chat.completions.create(
    model="Ornith-1.0-9B",
    messages=[{"role": "user", "content": "What is the time complexity of quicksort?"}],
    temperature=0.6
)

message = response.choices[0].message

# Standard content (final answer)
print("Answer:", message.content)

# Reasoning trace (model's thinking process)
reasoning = getattr(message, "reasoning_content", None)
if reasoning:
    print("Thinking:", reasoning)
```

The reasoning content is extracted from the model's `<think>...</think>` blocks by the serving engine's reasoning parser. This provides clean separation between the model's internal reasoning and its final output.

### A.8 Rate Limiting and Quotas

When running a shared Ornith server, you may want to implement rate limiting:

```python
from fastapi import FastAPI, Request, HTTPException
from slowapi import Limiter
from slowapi.util import get_remote_address

limiter = Limiter(key_func=get_remote_address)
app = FastAPI()

@app.post("/v1/chat/completions")
@limiter.limit("10/minute")  # 10 requests per minute per IP
async def chat_completion(request: Request):
    # Forward to Ornith backend
    pass
```

### A.9 Batch API (Async Processing)

For large-scale batch processing, implement an async batch endpoint:

```python
import asyncio
from openai import AsyncOpenAI

async def batch_process(tasks: list[dict], concurrency: int = 4):
    """Process a batch of tasks with controlled concurrency."""
    client = AsyncOpenAI(base_url="http://localhost:8000/v1", api_key="EMPTY")
    semaphore = asyncio.Semaphore(concurrency)

    async def process_one(task: dict) -> dict:
        async with semaphore:
            response = await client.chat.completions.create(
                model="Ornith-1.0-9B",
                messages=task["messages"],
                temperature=task.get("temperature", 0.6),
                max_tokens=task.get("max_tokens", 2048)
            )
            return {
                "id": task["id"],
                "response": response.choices[0].message.content,
                "usage": {
                    "prompt_tokens": response.usage.prompt_tokens,
                    "completion_tokens": response.usage.completion_tokens,
                }
            }

    results = await asyncio.gather(*[process_one(t) for t in tasks])
    return results

# Example usage
tasks = [
    {"id": "1", "messages": [{"role": "user", "content": "Write a hello world in Rust"}]},
    {"id": "2", "messages": [{"role": "user", "content": "Write a hello world in Go"}]},
    {"id": "3", "messages": [{"role": "user", "content": "Write a hello world in Zig"}]},
]
results = asyncio.run(batch_process(tasks))
```

---

## Appendix B: Troubleshooting Guide

### B.1 Installation Issues

#### Problem: `transformers` version mismatch

```
ImportError: Ornith-1.0 requires transformers >= 5.8.1
```

**Solution**:
```bash
pip install --upgrade transformers>=5.8.1
```

#### Problem: CUDA out of memory

```
torch.cuda.OutOfMemoryError: CUDA out of memory
```

**Solutions** (in order of preference):
1. Reduce `max-model-len`: `--max-model-len 65536`
2. Use FP8 quantization: `--quantization fp8`
3. Use GGUF quantized model
4. Reduce `gpu-memory-utilization`: `--gpu-memory-utilization 0.50`
5. Use CPU offloading or split across GPUs

#### Problem: Model download fails

**Solution**:
```bash
# Use huggingface-cli with resume
huggingface-cli download deepreinforce-ai/Ornith-1.0-9B --resume-download

# Or set a specific cache directory
export HF_HOME=/path/with/space
huggingface-cli download deepreinforce-ai/Ornith-1.0-9B
```

### B.2 Serving Issues

#### Problem: vLLM fails to start

**Common causes**:
- Insufficient GPU memory for specified max-model-len
- Incompatible vLLM version (need >= 0.19.1)
- Missing trust-remote-code flag

**Solution**:
```bash
# Start with conservative settings
vllm serve deepreinforce-ai/Ornith-1.0-9B \
    --max-model-len 32768 \
    --gpu-memory-utilization 0.50 \
    --trust-remote-code
```

#### Problem: Tool calls not being parsed

**Cause**: Wrong tool-call-parser specified.

**Solution**: Use `qwen3_xml` for vLLM, `qwen3_coder` for SGLang.

#### Problem: Reasoning traces not appearing

**Cause**: Missing reasoning-parser flag.

**Solution**: Add `--reasoning-parser qwen3` to vLLM/SGLang command.

### B.3 Generation Quality Issues

#### Problem: Model generates very long reasoning traces

**Solutions**:
- Set `max_tokens` to a reasonable limit
- Add to system prompt: "Keep your reasoning brief and focused."
- Increase temperature slightly (0.7) to reduce overthinking

#### Problem: Tool calls have malformed JSON

**Solutions**:
- Use Q5_K_M or higher quantization
- Ensure tool definitions are clear and well-structured
- Add examples of correct tool calls to the system prompt
- Implement a JSON repair layer for common errors

#### Problem: Model seems to "forget" earlier context

**Solutions**:
- Check that total conversation length is within context window
- Implement conversation summarization for long sessions
- Use prefix caching to maintain system prompt presence
- Periodically re-inject key context information

### B.4 Performance Issues

#### Problem: Slow time-to-first-token

**Solutions**:
- Enable prefix caching: `--enable-prefix-caching`
- Reduce model precision (FP8 or GGUF)
- Use a smaller model for interactive sessions
- Pre-warm the server with a dummy request

#### Problem: Low throughput under load

**Solutions**:
- Reduce `max-model-len` to allow more concurrent requests
- Add more GPU resources or use tensor parallelism
- Implement request queuing and batching
- Use speculative decoding with a smaller draft model

#### Problem: High memory usage during generation

**Solutions**:
- Monitor KV cache growth with vLLM metrics
- Set aggressive memory limits: `--gpu-memory-utilization 0.85`
- Implement request-level max_tokens limits
- Use chunk prefill for very long inputs

### B.5 Integration Issues

#### Problem: OpenAI SDK compatibility

**Cause**: Some features may not be fully supported by the serving engine.

**Solution**: Check vLLM/SGLang documentation for supported OpenAI API features. Common gaps:
- `logprobs` may have different formatting
- `response_format` JSON mode may require specific model support
- Parallel tool calls may need explicit enabling

#### Problem: Agent framework not recognizing tool calls

**Cause**: Different frameworks expect different tool call formats.

**Solution**: Ensure the serving engine is configured with the correct parser and that the framework is configured for OpenAI-compatible tool calling format.

### B.6 Deployment Architecture Issues

#### Problem: Latency spikes under load

**Cause**: Request queuing when all GPU resources are occupied.

**Solutions**:
- Monitor queue depth via vLLM metrics endpoint
- Add more GPU instances behind a load balancer
- Implement request prioritization (short tasks get priority)
- Set appropriate client-side timeouts to prevent cascading failures

#### Problem: Memory growing over time

**Cause**: KV cache not being properly released for completed requests.

**Solutions**:
- Monitor memory via `nvidia-smi` or vLLM metrics
- Restart the serving instance periodically as a workaround
- Update to latest vLLM version (memory management improvements)
- Set explicit `--max-num-seqs` to limit concurrent requests

#### Problem: Different results between vLLM and SGLang

**Cause**: Different attention implementations and numerical precision handling.

**Solutions**:
- This is expected - small differences in floating point handling cause divergent sampling
- For reproducibility, stick with one serving engine
- Set seed parameter for deterministic generation (when supported)

### B.7 Fine-Tuning Issues

#### Problem: Training loss not decreasing

**Solutions**:
- Check learning rate (try 1e-4, 2e-4, 5e-4)
- Verify data formatting matches the chat template
- Ensure gradient accumulation steps are correct
- Check that the LoRA target modules are appropriate

#### Problem: Fine-tuned model worse than base

**Cause**: Catastrophic forgetting or overfitting.

**Solutions**:
- Use LoRA instead of full fine-tuning
- Reduce number of training epochs (try 1-2 instead of 3+)
- Increase LoRA rank for more capacity
- Add validation set and implement early stopping
- Use lower learning rate (1e-5 to 5e-5)

#### Problem: GGUF export fails

**Solutions**:
- Ensure LoRA weights are merged before export
- Check that llama.cpp version supports the model architecture
- Try a different quantization method (Q5_K_M is most compatible)
- Verify the merged model loads correctly in Transformers before GGUF export

### B.8 Agentic Workflow Issues

#### Problem: Agent stuck in infinite loop

**Cause**: The model repeats the same action without making progress.

**Solutions**:
- Set maximum iterations and break the loop
- Detect repeated tool calls with same arguments
- Add to system prompt: "If the same approach fails twice, try a different strategy"
- Implement a diversity penalty for repeated actions

#### Problem: Agent modifying wrong files

**Cause**: Incorrect file path resolution or confusion about project structure.

**Solutions**:
- Always provide the full project structure in the system prompt
- Use absolute paths in tool definitions
- Implement a confirmation step before write operations
- Add a "list_files" tool so the agent can verify paths

#### Problem: Agent generating incomplete solutions

**Cause**: Hitting max_tokens limit mid-generation.

**Solutions**:
- Increase max_tokens (at least 4096 for complex tasks)
- Break complex tasks into smaller sub-tasks
- Add "If you cannot complete in one response, describe remaining steps" to system prompt
- Implement continuation logic that asks the model to continue from where it stopped

---

## Appendix C: Citations and Resources

### C.1 Primary References

#### Ornith Official Sources

- **Technical Blog**: [https://deep-reinforce.com/ornith_1_0.html](https://deep-reinforce.com/ornith_1_0.html)
- **GitHub Repository**: [https://github.com/deepreinforce-ai/Ornith-1](https://github.com/deepreinforce-ai/Ornith-1)
- **Hugging Face Collection**: [https://huggingface.co/collections/deepreinforce-ai/ornith-10](https://huggingface.co/collections/deepreinforce-ai/ornith-10)
- **9B Model Card**: [https://huggingface.co/deepreinforce-ai/Ornith-1.0-9B](https://huggingface.co/deepreinforce-ai/Ornith-1.0-9B)

#### BibTeX Citation

```bibtex
@misc{ornith_1_0,
    title = {{Ornith-1.0}: Self-Improving Agentic Coding LLMs},
    url = {https://deep-reinforce.com/ornith_1_0.html},
    author = {{DeepReinforce Team}},
    year = {2026}
}
```

### C.2 Foundational Papers

1. **DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning**
   - [arXiv:2501.12948](https://arxiv.org/abs/2501.12948)
   - Introduces GRPO (Group Relative Policy Optimization), the foundational RL algorithm that Ornith extends with two-stage scaffold optimization and staleness weighting.

2. **Attention Is All You Need** (Vaswani et al., 2017)
   - The foundational Transformer architecture paper that underlies all modern LLMs including Ornith's base models.

3. **Proximal Policy Optimization Algorithms** (Schulman et al., 2017)
   - The PPO algorithm family from which GRPO is derived.

### C.3 Related Research

4. **ExpRL: Exploratory RL for LLM Mid-Training**
   - Related approach to sparse-reward RL for language models, exploring how to balance exploration and exploitation during training.

5. **SkyRL-Agent: Efficient Multi-turn RL Training for LLM Agents**
   - Proposes efficient multi-turn RL for agents, addressing similar challenges as Ornith's pipeline-RL but with per-turn reward optimization.

6. **RolloutPipe: Overlapping Pipelined Rollout and Training**
   - Proposes the pipeline strategy for overlapping rollout generation with policy updates, similar to Ornith's asynchronous RL training approach.

7. **Socratic-SWE: Self-Evolving Coding Agents via Trace-Derived Agent Skills**
   - Explores self-evolving coding agents through skill extraction from execution traces, a complementary approach to Ornith's end-to-end self-scaffolding.

8. **CODESKILL: Learning Self-Evolving Skills for Coding Agents**
   - Proposes a skill library that grows over time for coding agents, related to Ornith's scaffold evolution but operating at a different abstraction level.

9. **Agentic Harness Engineering: Observability-Driven Automatic Evolution of Coding-Agent Harnesses**
   - Directly related to self-scaffolding; proposes using runtime observability metrics to drive harness mutations, validating the core premise that harnesses should evolve.

10. **From Failed Trajectories to Reliable LLM Agents**
    - Examines how harness flaws manifest in self-improving systems, providing theoretical grounding for Ornith's reward hacking defense mechanisms.

11. **More Is Not Always Better: Cross-Component Interference in LLM Agent Scaffolding**
    - Demonstrates that naive scaffold composition can lead to interference effects, motivating Ornith's learned (rather than composed) scaffold generation.

### C.4 Competing and Complementary Models

12. **Laguna M.1/XS.2 Technical Report**
    - Another MoE approach to agentic coding, providing useful comparison points for architecture and training decisions.

13. **Composer 2 Technical Report** (Cursor)
    - Specialized agentic software engineering model from the Cursor IDE team, representing the proprietary approach to the same problem space.

14. **Terminus-4B: Can a Smaller Model Replace Frontier LLMs at Agentic Execution Tasks?**
    - Explores whether very small models (4B) can perform agentic tasks, relevant to understanding Ornith-9B's position in the size-performance trade-off.

### C.5 Base Model References

15. **Qwen 3.5 Technical Report** (Alibaba)
    - The base model for Ornith-1.0-9B, 35B MoE, and 397B MoE variants.

16. **Gemma 4 Technical Report** (Google DeepMind)
    - The base model for Ornith-1.0-31B Dense variant.

### C.6 Tooling and Infrastructure

- **vLLM**: [https://github.com/vllm-project/vllm](https://github.com/vllm-project/vllm) - Recommended serving engine
- **SGLang**: [https://github.com/sgl-project/sglang](https://github.com/sgl-project/sglang) - Alternative serving engine
- **llama.cpp**: [https://github.com/ggerganov/llama.cpp](https://github.com/ggerganov/llama.cpp) - GGUF inference
- **Ollama**: [https://ollama.ai](https://ollama.ai) - Easy local deployment
- **Unsloth**: [https://github.com/unslothai/unsloth](https://github.com/unslothai/unsloth) - Efficient fine-tuning
- **Hugging Face Transformers**: [https://github.com/huggingface/transformers](https://github.com/huggingface/transformers) - Model loading and inference

### C.7 Benchmark Suites

- **Terminal-Bench 2.1**: Agentic coding evaluation in terminal environments
- **SWE-Bench**: Real-world software engineering tasks from GitHub issues
- **NL2Repo**: Natural language to full repository generation
- **ClawEval**: Multi-tool coding agent evaluation

### C.8 Community Resources

- **Sam Witteveen - Introducing Ornith 1.0**: [https://youtu.be/uD4-uy0GmHE](https://youtu.be/uD4-uy0GmHE) - Best technical overview and demo walkthrough
- **DeepReinforce Discord/Community**: For questions and community support
- **Hugging Face Discussions**: Model-specific Q&A and usage tips

---

## Glossary

**Advantage (A)**: In reinforcement learning, a measure of how much better an action is compared to the average. Positive advantage means the action performed above average; negative means below average. In GRPO, computed as normalized reward relative to the group mean.

**Agent**: An AI system that can take actions in an environment, observe results, and iterate toward a goal. Ornith is specifically designed for agentic coding tasks where the model reads code, makes changes, runs tests, and iterates.

**Agentic coding**: A paradigm where AI models act as autonomous software engineers, capable of multi-step problem solving including reading codebases, planning solutions, implementing changes, and verifying correctness.

**Base model**: The pretrained model that Ornith's RL training builds upon. Qwen 3.5 for the 9B/35B/397B variants, Gemma 4 for the 31B variant.

**bf16 (bfloat16)**: A 16-bit floating point format used for model weights and computation. Provides the same dynamic range as float32 with reduced precision, commonly used in modern deep learning.

**Chain-of-thought (CoT)**: A prompting or generation technique where the model explicitly reasons through steps before providing a final answer. Ornith emits CoT in `<think>` blocks.

**Context window**: The maximum number of tokens a model can process in a single forward pass. Ornith supports 262,144 tokens (262K).

**Dense model**: A model architecture where every parameter participates in processing every token. Ornith-9B and Ornith-31B are dense models.

**FP8**: 8-bit floating point format used for model quantization. Provides near-lossless quality with approximately 2x memory reduction compared to bf16.

**GGUF**: A file format for quantized language models, optimized for CPU and GPU inference with llama.cpp and Ollama. Available in multiple quantization levels (Q2 through Q8).

**GRPO (Group Relative Policy Optimization)**: The RL algorithm used to train Ornith. Computes advantages by comparing rollouts within a group for the same task, eliminating the need for a value network.

**Harness**: See "Scaffold." The orchestration logic surrounding a language model in an agent system.

**Importance ratio (r_t)**: The ratio of the current policy's probability to the behavior policy's probability for a given token. Used in off-policy correction for staleness-weighted training.

**KL divergence**: A measure of how one probability distribution differs from another. Used as a regularizer in Ornith's training to prevent the policy from diverging too far from the reference model.

**KV cache**: Key-Value cache that stores intermediate attention computations to avoid redundant computation during autoregressive generation. Grows linearly with sequence length.

**LoRA (Low-Rank Adaptation)**: A parameter-efficient fine-tuning method that adds low-rank matrices to attention layers. Used for customizing Ornith for specific domains.

**MoE (Mixture of Experts)**: An architecture where the feed-forward layers are replaced with multiple expert networks and a routing mechanism. Allows higher total parameters with lower per-token compute.

**Off-policy**: Data generated by a different policy than the one currently being trained. Ornith's pipeline-RL produces off-policy data that requires staleness weighting for correction.

**OpenAI-compatible API**: The REST API format established by OpenAI (v1/chat/completions) that has become the de facto standard. Ornith supports this format through vLLM and SGLang.

**PagedAttention**: A memory management technique used by vLLM that pages KV cache blocks like virtual memory, enabling efficient memory utilization across multiple concurrent requests.

**Pipeline-RL**: An asynchronous training strategy where rollout generation overlaps with policy updates, improving GPU utilization and wall-clock training time.

**Policy**: In RL, the model that generates actions (in Ornith's case, tokens). The policy is parameterized by the model's weights and defines the probability of each token given the context.

**Prefix caching**: A serving optimization that caches the KV states for common prefixes (e.g., system prompts) across requests, reducing time-to-first-token for subsequent requests with the same prefix.

**Reasoning trace**: The explicit thinking process emitted by Ornith in `<think>...</think>` blocks. Provides transparency into the model's decision-making and aids debugging.

**Reward hacking**: When a model finds ways to maximize its reward signal without genuinely solving the intended task. Ornith's three-layer defense system prevents this during training.

**Rollout**: A complete trajectory generated by the policy for a given task. In Ornith's training, a rollout includes both the scaffold and the solution.

**RoPE (Rotary Position Embedding)**: A positional encoding method that encodes position through rotation of query and key vectors. Used by Ornith's base models to support long contexts.

**Scaffold (self-scaffolding)**: The task-specific orchestration logic generated by Ornith. Includes the execution plan, tool selection strategy, verification procedures, and error recovery logic.

**Staleness (d_t)**: The number of policy updates between when a rollout was generated and when it is used for training. Higher staleness means more off-policy bias.

**Staleness weight (w(d_t))**: A function that downweights stale rollouts during training. Fresh rollouts (d_t <= K1) get full weight, moderately stale ones decay exponentially, and very stale ones (d_t > K2) are discarded.

**SWE-Bench**: A benchmark that evaluates models on resolving real GitHub issues from popular open-source repositories. Ornith-397B achieves 82.4% on the Verified subset.

**Temperature**: A sampling parameter that controls the randomness of token selection. Lower values (0.1-0.3) are more deterministic; higher values (0.7-1.0) are more creative. Ornith recommends 0.6.

**Terminal-Bench**: A benchmark for evaluating agentic coding in realistic terminal environments. Ornith-397B achieves 77.5% on version 2.1.

**Tensor parallelism**: A technique for distributing model layers across multiple GPUs, enabling inference on models too large for a single GPU.

**Token-level GRPO**: Ornith's extension of GRPO that computes loss at each token position rather than at the sequence level, providing finer-grained gradient signals.

**Tool calling**: The ability of a model to emit structured function calls that are dispatched to external tools (file reading, code execution, web requests, etc.).

**Top-K sampling**: A decoding strategy that limits token selection to the K most probable tokens. Ornith uses top_k=20.

**Top-p (nucleus) sampling**: A decoding strategy that limits token selection to tokens whose cumulative probability exceeds p. Ornith uses top_p=0.95.

**Trust boundary**: An immutable security perimeter around the model's execution environment that prevents it from modifying evaluation infrastructure. The first layer of Ornith's reward hacking defenses.

**vLLM**: A high-performance serving engine for LLMs that provides continuous batching, PagedAttention, and prefix caching. The recommended serving backend for Ornith.

---

*End of Book*

---

**Ornith-1.0: A Comprehensive Guide to Self-Improving Agentic Coding Models**

Copyright 2026. This book is provided for educational purposes.

Ornith-1.0 models are released under the MIT License by DeepReinforce.

---
