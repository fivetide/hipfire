routes: RaonAr RaonSpec
auto gfx1151: raon_routes

- **Raon-1-mini** (arch 19):
  the allowlisted routes are AR and DFlash2 on one device. With
  `serve.vmm_batch`, Raon-1-mini stages engine lanes on gfx1151 when one device
  holds the whole model. DFlash2 window lanes (`serve.batch_spec`) also need the
  default `speculation.raon_dflash_rollback = "recurrence"`. On gfx1151 only,
  `auto` runs single-device loads (AR, or DFlash2 with its speculator) on the
  engine loop. Raon-1-mini on another arch, with another speculator or on
  several devices keeps its legacy loop.
