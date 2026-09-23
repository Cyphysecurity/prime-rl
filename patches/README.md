# Renderer integration

The local renderer changes are preserved in `renderers-verbatim-chatml.patch`.
Base renderer commit: `6597924fdc0edf100011c4a73741a6c9d03ec66e`. The parent repository pins this
submodule commit; the patch adds the explicit text-only `chatml-verbatim` renderer,
its configuration/exports, documentation and CPU tests.

Apply once in a clean checkout after initializing submodules:

```bash
git submodule update --init --recursive
git -C deps/renderers apply --check ../../patches/renderers-verbatim-chatml.patch
git -C deps/renderers apply ../../patches/renderers-verbatim-chatml.patch
uv sync
```

A checkout whose renderer is already patched does not need the apply step.
The integration is distributed as a patch because the submodule remote is
the upstream renderer repository; no unpushed submodule commit is required.
