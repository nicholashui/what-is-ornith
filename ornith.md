# Ornith-1.0: A Practical Guide

**Self-Improving Agentic Coding LLMs from DeepReinforce**

*Updated June 27, 2026 — Incorporating official sources + early YouTube coverage and local testing insights*

---

## Table of Contents

1. [What is Ornith-1.0?](#1-what-is-ornith-10)
2. [The Ornith Model Family](#2-the-ornith-model-family)
3. [Performance & Benchmarks](#3-performance--benchmarks)
4. [Core Technology: Self-Scaffolding](#4-core-technology-self-scaffolding)
5. [Getting Started: Local Inference](#5-getting-started-local-inference)
6. [Production Serving](#6-production-serving)
7. [Real-World Demos & Agentic Workflows](#7-real-world-demos--agentic-workflows)
8. [Best Practices for Agent Builders](#8-best-practices-for-agent-builders)
9. [Limitations & Early Community Feedback](#9-limitations--early-community-feedback)
10. [Resources & Citation](#10-resources--citation)

---

## 1. What is Ornith-1.0?

Ornith-1.0 is a family of open-source (MIT-licensed) **agentic coding LLMs** released by DeepReinforce in late June 2026. 

Unlike traditional models that only generate solutions, Ornith models **learn to generate their own task-specific scaffolds and harnesses** during training. This "self-scaffolding" capability allows them to autonomously design orchestration logic for complex agentic workflows.

### Key Highlights
- **Four model sizes**: 9B Dense, 31B Dense, 35B MoE, and 397B MoE flagship.
- **Self-improving via RL**: Models jointly optimize both the scaffold (harness) and the solution rollout.
- **Strong agentic performance**: Competitive with or beating closed models like Claude Opus 4.7 on Terminal-Bench and SWE-Bench for open models of similar scale.
- **Practical for local use**: Especially the 9B variant with GGUF quantization.
- **OpenAI-compatible** with native tool calling and reasoning traces (`<think>` blocks).

Early YouTube coverage (Sam Witteveen intro + multiple local testing videos) highlights its potential for fully private, offline agentic coding systems.

---

## 2. The Ornith Model Family

| Model              | Architecture | Base Model     | Best For                          | Approx. Size (bf16) |
|--------------------|--------------|----------------|-----------------------------------|---------------------|
| Ornith-1.0-9B     | Dense       | Qwen 3.5      | Local/edge deployment, fast iteration | ~19 GB             |
| Ornith-1.0-31B    | Dense       | Gemma 4       | Balanced local/server use        | —                  |
| Ornith-1.0-35B    | MoE         | Qwen 3.5      | Strong performance with efficiency | —                  |
| Ornith-1.0-397B   | MoE (Flagship) | Qwen 3.5   | Maximum performance              | —                  |

**Common traits**:
- Post-trained on strong base models.
- Designed for agentic coding: planning, tool use, code generation in realistic environments.
- Support long context (up to 262K in serving recipes).
- Emit structured reasoning (`<think> ... </think>`) and tool calls.

---

## 3. Performance & Benchmarks

Ornith models show strong results on agentic coding benchmarks. The 9B variant (featured heavily in local testing videos) often outperforms larger models.

### Ornith-1.0-9B Highlights

| Benchmark                    | Ornith-1.0-9B | Qwen3.5-9B | Gemma4-31B |
|-----------------------------|---------------|------------|------------|
| Terminal-Bench 2.1 (Terminus-2) | **43.1**     | 21.3      | 42.1      |
| SWE-Bench Verified          | **69.4**     | 53.2      | 52.0      |
| SWE-Bench Pro               | **42.9**     | 31.3      | 35.7      |
| ClawEval Avg                | **63.1**     | 53.2      | 48.5      |

**Flagship (397B MoE)**:
- Terminal-Bench 2.1: **77.5** (beats Claude Opus 4.7 at 70.3)
- SWE-Bench Verified: **82.4** (competitive with Opus 4.7)

The 35B MoE also punches above its weight, sometimes beating much larger Qwen 3.5-397B on Terminal-Bench.

---

## 4. Core Technology: Self-Scaffolding

### How It Works
During RL training, Ornith uses a **two-stage process**:

1. **Scaffold Proposal**: Given a task and previous scaffold, the model proposes an improved harness/orchestration logic.
2. **Solution Rollout**: It then generates a solution conditioned on the new scaffold.

Rewards from successful rollouts update **both** the scaffold generator and the solution generator. This allows task-specific strategies to emerge automatically.

### Reward Hacking Safeguards
- Immutable execution environments
- Deterministic monitors that zero out invalid actions
- Frozen LLM judge as a veto layer

This approach reduces reliance on hand-crafted prompts and harnesses — highly relevant for builders of self-refining multi-agent systems.

---

## 5. Getting Started: Local Inference

### Recommended Starting Point: 9B GGUF
The **9B model** (especially quantized GGUF versions ~5.6–9.5 GB) is the most practical for local use on consumer hardware, Macs, or machines with 16GB+ VRAM.

### Quick Local Test (Transformers)
```python
from transformers import AutoModelForCausalLM, AutoTokenizer

model_name = "deepreinforce-ai/Ornith-1.0-9B"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(
    model_name, dtype="auto", device_map="auto"
)

messages = [{"role": "user", "content": "Write a Python function is_prime(n). Keep it short."}]
text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

inputs = tokenizer(text, return_tensors="pt").to(model.device)
generated = model.generate(
    **inputs, max_new_tokens=512, do_sample=True,
    temperature=0.6, top_p=0.95, top_k=20
)

output_ids = generated[0][inputs.input_ids.shape[1]:]
content = tokenizer.decode(output_ids, skip_special_tokens=True)
print(content)
```

### Parsing Reasoning
```python
text = tokenizer.decode(output_ids, skip_special_tokens=True)
if "</think>" in text:
    reasoning, answer = text.split("</think>", 1)
    reasoning = reasoning.replace("<think>", "").strip()
    answer = answer.strip()
else:
    reasoning, answer = "", text.strip()
```

**Recommended sampling**: `temperature=0.6`, `top_p=0.95`, `top_k=20`.

### Local Hardware Notes (from testing videos)
- Full precision 9B can use 70GB+ VRAM due to long chain-of-thought traces.
- **GGUF quantized versions** make it very usable on consumer GPUs and Macs.
- Use vLLM with `--gpu-memory-utilization 0.5` or lower for memory-constrained setups.
- Works well with Ollama / llama.cpp for easy local deployment.

---

## 6. Production Serving

### vLLM (Recommended)
```bash
vllm serve deepreinforce-ai/Ornith-1.0-9B \
    --served-model-name Ornith-1.0-9B \
    --host 0.0.0.0 --port 8000 \
    --max-model-len 262144 \
    --gpu-memory-utilization 0.90 \
    --enable-prefix-caching \
    --enable-auto-tool-choice --tool-call-parser qwen3_xml \
    --reasoning-parser qwen3 \
    --trust-remote-code
```

### SGLang
```bash
python -m sglang.launch_server \
    --model-path deepreinforce-ai/Ornith-1.0-9B \
    --served-model-name Ornith-1.0-9B \
    --host 0.0.0.0 --port 8000 \
    --context-length 262144 \
    --mem-fraction-static 0.85 \
    --tool-call-parser qwen3_coder \
    --reasoning-parser qwen3
```

### OpenAI-Compatible Client Example
```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="EMPTY")

response = client.chat.completions.create(
    model="Ornith-1.0-9B",
    messages=[{"role": "user", "content": "What is the weather in Paris?"}],
    temperature=0.6, top_p=0.95, max_tokens=1024
)

message = response.choices[0].message
print("Reasoning:", getattr(message, "reasoning_content", None))
print("Answer:", message.content)
```

---

## 7. Real-World Demos & Agentic Workflows

### Notable Demos (from Sam Witteveen)
- **SVG Pelican Drawing**: Generates clean SVG code for a pelican illustration.
- **RAG Q&A**: Answers questions using provided context with strong reasoning.
- **Adaptive Weather Harness**: Writes Python code using `requests`. When told no API key is available, it automatically switches to the free Open-Meteo API and rewrites the script accordingly (coordinates, weather codes, emojis, descriptions).
- **Twitter AI News Scraper**: Creates a harness to fetch recent AI news without an API key by suggesting accounts and using direct requests.

### Local Testing Highlights (from community videos)
- **Bug Fixing with Hermes Agent**: Identified and fixed a logic bug in a World Cup 2026 tracker app (incorrect tie-breaking logic). Used 22 tool calls and resolved it in ~3 minutes.
- **Interactive Simulations**: Generated a fully working animated chicken grill simulation (flames, rotating skewers, cooking stages from raw → golden → burnt) as HTML/JS.
- **Recursion Bug Fix**: Correctly diagnosed and fixed a subtle recursion issue in a Lisp-style list flattening function.
- **Self-Fixing Loops**: In Agent OS setups, Ornith writes code, runs it, detects bugs, and iterates fixes autonomously.

### Agent Framework Integration
Ornith works excellently with:
- **Hermes** (strong synergy for agent orchestration)
- Agent OS / Kanban-style local agent teams
- OpenHands-style coding agents
- Local chat + loop engines for self-improvement
- IDEs like Zed

Many early testers run it fully locally in private workspaces for privacy, zero cost, and no rate limits.

---

## 8. Best Practices for Agent Builders

### Sampling & Reasoning
- Use `temperature=0.6` for most agentic tasks (balances creativity and reliability).
- Always parse and log the `<think>` reasoning trace for transparency and debugging.
- Leverage long context (262K) for large codebases or RAG-augmented tasks.

### Building on Self-Scaffolding Strengths
- Let Ornith propose candidate harnesses or critic prompts, then evaluate/refine them with your own critic loops.
- Use it as a strong base for spec-driven or iterative refinement agents.
- Hybrid setups work well: Ornith for dynamic scaffold generation + stronger models for final execution or verification.

### Quantization & Deployment
- **GGUF Q4_K_M or Q5** offers excellent speed/quality trade-off for the 9B.
- Test tool-calling fidelity at your target quantization level.
- Enable prefix caching in vLLM/SGLang for repeated context scenarios.

### Workflow Ideas
- Private offline agent workspace (no data leaves device)
- Self-fixing code generation loops
- Dynamic tool/harness creation for new tasks
- Multi-agent teams where Ornith handles planning/scaffolding

---

## 9. Limitations & Early Community Feedback

### Current Limitations
- Primarily optimized for **agentic coding** — not a general-purpose chat or creative model.
- Long chain-of-thought traces make inference slower than typical models.
- Full-precision 9B requires significant VRAM; quantized versions are more practical.
- Still very new (released June 25–26, 2026) — real-world production patterns are still emerging.
- No native vision/multimodal capabilities.

### Early Community Impressions (YouTube & Testing)
- **Highly praised** for adaptive harness creation and agentic reasoning.
- 9B GGUF is the sweet spot for most local users.
- Excellent privacy/offline story.
- Some note it can be verbose due to detailed reasoning.
- Strong synergy with existing agent frameworks (especially Hermes).

---

## 10. Resources & Citation

### Official Links
- **GitHub**: https://github.com/deepreinforce-ai/Ornith-1
- **Hugging Face Collection**: https://huggingface.co/collections/deepreinforce-ai/ornith-10
- **Technical Blog**: https://deep-reinforce.com/ornith_1_0.html
- **9B Model**: https://huggingface.co/deepreinforce-ai/Ornith-1.0-9B (and GGUF variants)

### Key Videos
- Sam Witteveen – *Introducing Ornith 1.0* (best technical overview + demos): https://youtu.be/uD4-uy0GmHE
- Fahd Mirza – Local 9B testing and real tasks
- Various local run / Agent OS integration demos

### Recommended Citation
```bibtex
@misc{ornith_1_0,
    title = {{Ornith-1.0}: Self-Improving Agentic Coding LLMs},
    url = {https://deep-reinforce.com/ornith_1_0.html},
    author = {{DeepReinforce Team}},
    year = {2026}
}
```

---

**Ornith-1.0 represents a meaningful step toward models that can help design their own cognitive tools.** It is particularly exciting for developers building private, local-first, or self-improving agent systems.

*This guide synthesizes official documentation, the GitHub repository, technical blog, and early YouTube coverage as of June 27, 2026.*

---

*Happy building with Ornith!* 🦢

**File created**: `/home/workdir/artifacts/ornith.md`