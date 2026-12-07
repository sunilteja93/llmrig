# LLMRig v0.12.1: Ollama benchmark context consistency

This patch fixes an issue where correctness smoke requests silently capped the requested context at 32,768 tokens, even when the benchmark requested 65,536 or more.

- Preserve the requested context in warm-up, throughput and correctness requests.
- Capture resident context and memory after throughput, before smoke requests.
- Report mismatched or unavailable runtime context evidence in CLI, JSON, Markdown and benchmark passport warnings.
- Add mocked regression coverage for 4K, 8K, 16K, 32K, 64K and 128K allocations, measurement ordering and unavailable or mismatched runtime evidence.

Short prompts do not verify full context capacity, long-prompt retention or peak memory. The existing race context limit is unchanged. No live 64K hardware validation is claimed.

Upgrade: `pipx upgrade llmrig` or `python -m pip install --upgrade llmrig==0.12.1`.
