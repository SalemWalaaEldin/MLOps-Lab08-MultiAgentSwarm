# Deploying Local LLMs with Ollama for Multi-Agent Workflows

## Benefits of Local Model Inference
Running quantized open-weight models locally via Ollama provides strong advantages for lab environments, prototyping, and privacy-sensitive applications:
- **Data privacy:** Documents, database records, and intermediate agent state never leave the local machine.
- **Zero per-token API fees:** Iterative multi-agent loops (research, drafting, critique, retries) can run repeatedly without incurring cloud billing spikes.
- **Offline repeatability:** Once models are pulled, experiments remain reproducible regardless of internet connectivity or upstream API changes.

## Practical Trade-offs and Tuning
Local small language models (3B–8B parameters) require thoughtful configuration to behave reliably inside multi-agent graphs:
- **Role-specific temperatures:** Use `temperature=0.0` for tool calling, extraction, and strict judging; use slightly higher temperatures (`0.3`–`0.5`) for prose synthesis and drafting.
- **Context window sizing:** Explicitly setting `num_ctx` avoids unexpected truncation when prompts combine system rules, retrieved evidence, drafts, and critique feedback.
- **Thinking-tag handling:** Reasoning-capable models (such as the Qwen3 family) may emit `<think>...</think>` blocks. Disabling verbose reasoning or stripping `<think>` tags keeps downstream parsers and logs clean.
- **Embedding pairing:** Lightweight local embedding models such as `nomic-embed-text` complement chat models by powering fast semantic retrieval over local markdown and text corpora.
- **Hardware awareness:** Loading multiple distinct models simultaneously increases RAM/VRAM swapping overhead. Sharing a single capable local model (with specialized prompts, tools, and temperatures per node) keeps execution responsive on consumer laptops.
