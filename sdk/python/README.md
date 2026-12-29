# `geometer-memory` (Python SDK)

Zero-dependency Python client for [Geometer Memory](https://memory.geometer.dev): local agent memory, bitemporal scoped facts, policy provenance, guarded actions, LangGraph Store integration, and offline-verifiable signed receipts.

## Install

```sh
pip install geometer-memory
```

## Quickstart

```python
import geometer_memory

# All symbols are also available via the backwards-compatible `geometerdb` module name.
```

## LangGraph Memory Integration (`GeometerLangGraphStore`)

`geometer_langgraph` implements the LangGraph `BaseStore` interface (`put`, `get`, `search`, `delete`, `list_namespaces`, `batch`, plus async `aput`/`aget`/`asearch`/`adelete`/`alist_namespaces`/`abatch`) and Geometer-native safety APIs (`recall_with_receipt`, `prepare_action`, `commit_action`, `reconcile_action`, `forget_subject`, `verify_receipt`) with **zero extra dependencies**.

### Core Invariants Enforced

- **Remembering ≠ permission to act:** `get`, `search`, and `recall_with_receipt` always carry `permission_to_act = False` and a signed `ContextReceipt`.
- **Epistemic write guard:** Agent writes default to `observation` (or `experience`/`opinion`) and can never silently overwrite authoritative `world` policy facts (routed to quarantine and raising `GeometerWriteQuarantinedError(PermissionError)`).
- **Namespace & `agent ∩ user` isolation:** LangGraph `(tenant, namespace, key)` tuples map cleanly onto Geometer taxonomy prefix cones and delegated subject scopes (`user:<id>`).

### Embedded CLI / Stdio Mode (Zero TCP Ports)

```python
from geometer_langgraph import GeometerLangGraphStore

with GeometerLangGraphStore.from_cli(
    "./geometer.db",
    agent_id="support_bot",
    user_id="cust_418",
    default_branch="india_retail",
) as store:
    store.put(("india_retail", "tickets"), "pref", {"language": "hi"})
    results = store.search(("india_retail", "tickets"), query="language")
    assert results.permission_to_act is False
    assert store.verify_receipt(results.receipt).ok

    checked = store.prepare_action(
        "billing.issue_credit",
        namespace=("india_retail",),
        require=[{"entity": "policy_india", "predicate": "policy.max_credit_usd", "live": True}],
        args={"amount_usd": 1500},
    )
```

### HTTP Server Mode (`geometerdb serve`)

```python
from geometer_langgraph import GeometerLangGraphStore

store = GeometerLangGraphStore.from_url(
    "http://127.0.0.1:7432",
    agent_id="support_bot",
    user_id="cust_418",
    token="...",
)
```

## Migrating from `geometerdb` (`0.1.x`)

In `v0.2.0`, the open-source Python package moved from `geometerdb` to **`geometer-memory`** (mirroring `@geometer/memory` on npm):

1. Replace `geometerdb` with `geometer-memory` in your `pyproject.toml` or `requirements.txt`.
2. Update imports to `import geometer_memory` (legacy `import geometerdb` continues working cleanly as an alias).

## License

Apache-2.0 — see [GeometerLabs/geometer-memory](https://github.com/GeometerLabs/geometer-memory).
