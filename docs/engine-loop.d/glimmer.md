routes: GlimmerAr GlimmerSpec
auto gfx1151: glimmer_ar

- **Muse Glimmer** (arch 14):
  the allowlisted routes are AR and its inline DFlash. With `serve.vmm_batch`,
  its AR loads stage engine lanes. On gfx1151 only, `auto` runs single-device AR
  loads without a DFlash drafter on the engine loop. A load with a DFlash
  drafter, on another arch or on several devices keeps its legacy loop. The
  speculative turns of a Muse Glimmer 1.5 DFlash-2 load run the engine spec loop
  under every `generation.engine_loop` value (HIPF-1623).
