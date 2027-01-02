routes: Qwen2Ar Qwen2Spec
auto any: qwen2_ar

- **Qwen2** (arch 7):
  the allowlisted routes are AR and spec. With `serve.vmm_batch`, Qwen2 stages
  engine lanes. `auto` runs AR without a speculator on the engine loop on every
  arch. A load with a speculator keeps its legacy loop.
