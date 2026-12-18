# Agent Note: Carry the one-bit experiment across machines

Status: implemented

## Problem

The [gate demo](2026-12-17-portable-learning.md) reproduces the older two-execution example. The more useful one-action setting depended on a machine-local model archive. A clean clone could verify its counts but not rerun learning.

## Decision

[Export both 616-row public feature banks](../../../../lab/portable_rehearsal/README.md) losslessly as unsigned BF16 bit patterns, after verifying source hashes. Keep synthetic metadata separate from model inputs. Reuse the original random schedule. Expose a NumPy-only weight update, one public sample per call, and a separately loadable reader containing no pending experience. Validate against the published choices and warm starts.

## Alternatives considered

Shipping only expected answers cannot exercise new updates. A tiny artificial problem would not check the real activation geometry. Copying the full GPU workspace would include large, nonportable files and unnecessary external data.

## Consequences

This is a modest public data extract, not a distribution of Qwen. Numerical replay can be sensitive to hardware and NumPy builds; discrepancies must be visible. New text still needs the original pinned host and input procedure. The earlier demo and this one answer different questions and both remain active.
