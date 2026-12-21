# Multi-stage reproducible build for the Geometer Memory / GeometerDB CLI
# using the same pinned Rust toolchain as the native release archives.
FROM rust:1.96.1-bookworm AS builder
WORKDIR /usr/src/geometer-memory
COPY Cargo.toml Cargo.lock ./
COPY crates ./crates
RUN cargo build --release --locked -p geometerdb-cli --bin geometerdb \
    && ./target/release/geometerdb demo \
    && ./target/release/geometerdb test --template support

FROM debian:bookworm-slim AS runtime
RUN groupadd --gid 10001 geometer \
    && useradd --uid 10001 --gid geometer --home-dir /data --create-home geometer
COPY --from=builder /usr/src/geometer-memory/target/release/geometerdb /usr/local/bin/geometerdb
COPY LICENSE /usr/share/doc/geometer-memory/LICENSE
WORKDIR /data
USER 10001:10001
EXPOSE 7432
ENTRYPOINT ["geometerdb"]
CMD ["demo"]
