# Developer task runner for the unified Geometer Memory workspace.
# For optional controlled-concurrency exploration (`geo-search` / `geo-replay`),
# see docs/EXPLORE_INTEGRATION.md.
.PHONY: test test-offline gates purity isolation boundary clients bench-scoped bench-poison-validate pilot

CARGO_JOBS ?= 4

test:
	cargo test --workspace -j $(CARGO_JOBS)

test-offline:
	CARGO_NET_OFFLINE=true cargo test --workspace -j $(CARGO_JOBS)

purity:
	./scripts/check-core-purity.sh

isolation:
	./scripts/check-verify-isolation.sh

boundary:
	./scripts/check-open-source-boundary.sh

clients:
	./scripts/test-clients.sh

bench-scoped:
	cargo run --release -j $(CARGO_JOBS) -p geometerdb-cli -- bench scoped-read --scales 1,10,100

bench-poison-validate:
	python3 bench/memory/poison-suite/run_bench.py --validate-fixtures

pilot:
	cargo test -j $(CARGO_JOBS) -p geometerdb-cli --test billing_credit_pilot -- --nocapture

gates: purity isolation boundary bench-poison-validate
