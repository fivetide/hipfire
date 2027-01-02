routes: DotsOcr
auto any: dots_ocr_text_ar

- **dots-ocr** (arch 8):
  the allowlisted route serves text and image requests. With `serve.vmm_batch`,
  dots-ocr stages engine lanes. `auto` runs text AR without a speculator on the
  engine loop on every arch. Image requests require explicit `engine` and keep
  the legacy loop under `auto`. A load with a speculator keeps its legacy loop.
