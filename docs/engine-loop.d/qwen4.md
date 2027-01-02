routes: Qwen4Ar Qwen4Spec
auto any: qwen4 p.is_flash_next()
auto gfx1151: qwen4 p.is_moe_35b()

- **Qwen4** (arch 16):
  the allowlisted routes are AR (text and, without a drafter, one-image
  Flash-Next turns) and MTP / DFlash2 on a Single load. With `serve.vmm_batch`,
  Qwen4 stages engine lanes. `auto` runs Flash-Next on the engine loop on every
  arch. On gfx1151 only, `auto` also runs Qwen4-35B-A3B on a single device
  (`serve.continuous_batch_size = 1`, AR without a drafter or DFlash2). Other
  Qwen4 loads keep their legacy loop.
