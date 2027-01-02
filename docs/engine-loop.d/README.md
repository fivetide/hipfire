# docs/engine-loop.d: one file for each model family

The [Engine loop routes](../CONFIG.md#engine-loop-routes) list in
`docs/CONFIG.md` is generated. Do not edit it by hand. Each model family has
one fragment here. `cargo xtask regen` writes the fragments into the list, in
the order of the file names without `.md` (`qwen35` before `qwen35-vl`). The
pre-commit hook runs the command when a commit changes a fragment.

A PR that changes what the engine loop does for one family changes only the
fragment of that family. A new family gets a new fragment. Do not write
family text into the `generation.engine_loop` rows of `docs/CONFIG.md`.

## Format

A fragment has header lines, then a blank line, then one bullet. The bullet
has a label line and one or more body lines:

```
routes: MapleAr
auto gfx1151: maple

- **Maple-Preview** (arch 15):
  the allowlisted route is AR. ...
```

- `routes: <variant>...`: the `GenerationRoute` variants of `ENGINE_ROUTES`
  (`crates/hipfire-generate/src/engine/mod.rs`) that the family uses. A
  variant can be in more than one fragment.
- `auto <gate>: <term>...`: one line for each kind of load that
  `generation.engine_loop = "auto"` runs on the engine loop. The terms are the
  terms of `auto_runs_engine` that are true for such a load. A term is a
  parameter of `auto_runs_engine`, or a call `p.name()` on the parameter `p`
  of an `is_some_and` closure, for example `qwen4 p.is_flash_next()`.
  `<gate>` is `any` when `auto_runs_engine` then returns true on every arch.
  Else it is the arches on which it returns true, for example `gfx1151`. A
  family without an `auto` line keeps its legacy loop under `auto`.
- The label line names the family. Change it only when the family gets a new
  name. The list shows the label line, then the body lines as one line, with a
  blank line between two families. Thus a change to the body of one family, or
  a new family, does not touch the lines next to the body of another family,
  and git merges two PRs that change two families.

Git cannot merge two shapes in the list: two new families with no family
between them in the order, and two changes to one fragment. On a conflict in
the list, keep either side of the list and resolve each fragment. Then run
`cargo xtask regen`: it writes the list again from the fragments.

The gate is the arch test of `auto_runs_engine` only. A helper can have its
own arch test, for example `Deepseek4Bundle::engine_auto_supported` admits
only a gfx1151 MQ2R backend. Write such a limit in the body.

## Check

`scripts/check-lifecycle.py` (in `scripts/ci-gates.sh`) fails in these
cases:

- The list in `docs/CONFIG.md` is not equal to the fragments.
- A variant of `ENGINE_ROUTES` is in no fragment, or a fragment names a
  variant that is not in `ENGINE_ROUTES`.
- A term of `auto_runs_engine` is in no `auto` line, or an `auto` line names
  a term that `auto_runs_engine` does not have.
- The gate of an `auto` line is not the gate that `auto_runs_engine` gives.
- The check cannot read `auto_runs_engine`, for example a name that is not a
  term, or a `match`. Then change the function, or extend `engine_code` in
  the script.

The check does not read the bullet text. The reviewer compares it with the
code.
