routes: LlamaAr LlamaSpec

- **LLaMA** (arch 0 and arch 1):
  the allowlisted routes are AR and spec. With `serve.vmm_batch`, LLaMA stages
  engine lanes. `auto` keeps LLaMA, Mistral and dense Qwen3 loads on their
  legacy loop.
