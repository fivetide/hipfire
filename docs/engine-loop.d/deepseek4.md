routes: Deepseek4Ar
auto any: deepseek4_ar

- **DeepSeek V4** (arch 9):
  the allowlisted route is AR on one device, with the G9 forward. With
  `serve.vmm_batch`, DeepSeek V4 stages engine lanes. The lanes require gfx1151,
  F32 KV, no drafter and `serve.batch_exact = "off"`. `auto` runs Flash MQ2R AR
  on the engine loop on a single gfx1151 with replicated F32 KV, six experts per
  token and no drafter. Other DeepSeek V4 loads keep their legacy loop.
