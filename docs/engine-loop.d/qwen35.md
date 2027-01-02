routes: QwenAr QwenDflash
auto gfx1151: qwen35_text

- **Qwen3.5** (arch 5 and arch 6):
  the allowlisted routes are text AR, DFlash and MTP on one device. With
  `serve.vmm_batch`, Qwen3.5 stages engine lanes: AR loads, and greedy DFlash
  and MTP window lanes on the engine lane store. On gfx1151 only, `auto` runs
  single-device text loads (AR and MTP, no vision tower) on the engine loop. A
  load with a DFlash draft, on another arch, with a vision tower or on several
  devices keeps its legacy loop.
