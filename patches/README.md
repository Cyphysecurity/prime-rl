# SU dependency integration

The parent repository pins upstream dependency commits and preserves the SU
additions in patches, so a fresh checkout needs no unpublished submodule commit.

| Submodule | Pinned base | Patch |
| --- | --- | --- |
| `deps/renderers` | `d4707862ac83aa3773c21f4096aec72bd17b91e4` | `renderers-verbatim-chatml.patch` |
| `deps/verifiers` | `f646beb37eef51869f886f244456e3d07818e4d6` | `verifiers-rollout-lifecycle.patch` |

The renderer patch adds fixed generation prefixes and the explicit text-only
`chatml-verbatim` renderer, with configuration/exports, documentation and CPU tests.
The verifier patch propagates cancellation through the client/server/worker pool
and preserves completed rollout outcomes when a final generation reaches its limit.

Apply once in a clean checkout after initializing submodules:

```bash
git submodule update --init --recursive
git -C deps/renderers apply --check ../../patches/renderers-verbatim-chatml.patch
git -C deps/renderers apply ../../patches/renderers-verbatim-chatml.patch
git -C deps/verifiers apply --check ../../patches/verifiers-rollout-lifecycle.patch
git -C deps/verifiers apply ../../patches/verifiers-rollout-lifecycle.patch
uv sync
```

A submodule already patched at the stated base does not need its apply step.
Both patches must reverse-apply cleanly after installation:

```bash
git -C deps/renderers apply --check --reverse ../../patches/renderers-verbatim-chatml.patch
git -C deps/verifiers apply --check --reverse ../../patches/verifiers-rollout-lifecycle.patch
```
