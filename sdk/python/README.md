# `geometer-memory` (Python SDK)

Zero-dependency Python client for [Geometer Memory](https://memory.geometer.dev): local agent memory, bitemporal scoped facts, policy provenance, guarded actions, and offline-verifiable signed receipts.

## Install

```sh
pip install geometer-memory
```

## Quickstart

```python
import geometer_memory

# All symbols are also available via the backwards-compatible `geometerdb` module name.
```

## Migrating from `geometerdb` (`0.1.x`)

In `v0.2.0`, the open-source Python package moved from `geometerdb` to **`geometer-memory`** (mirroring `@geometer/memory` on npm):

1. Replace `geometerdb` with `geometer-memory` in your `pyproject.toml` or `requirements.txt`.
2. Update imports to `import geometer_memory` (legacy `import geometerdb` continues working cleanly as an alias).

## License

Apache-2.0 — see [GeometerLabs/geometer-memory](https://github.com/GeometerLabs/geometer-memory).
