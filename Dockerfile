# syntax=docker/dockerfile:1

# ---------- build ----------
FROM rust:1.100-bookworm AS builder

ARG HTTP_PROXY
ARG HTTPS_PROXY
ENV HTTP_PROXY=${HTTP_PROXY}
ENV HTTPS_PROXY=${HTTPS_PROXY}
ENV http_proxy=${HTTP_PROXY}
ENV https_proxy=${HTTPS_PROXY}

WORKDIR /build

# Compile dependencies first so source changes do not invalidate the cache.
COPY Cargo.toml Cargo.lock ./
RUN mkdir src && echo 'fn main() {}' > src/main.rs \
    && cargo build --release --locked \
    && rm -rf src

COPY src ./src
RUN touch src/main.rs && cargo build --release --locked

# ---------- runtime ----------
FROM debian:bookworm-slim

ARG HTTP_PROXY
ARG HTTPS_PROXY
RUN if [ -n "$HTTP_PROXY" ]; then export http_proxy="$HTTP_PROXY" https_proxy="$HTTPS_PROXY"; fi; \
    apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates curl libstdc++6 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /build/target/release/candle-serve /usr/local/bin/candle-serve
COPY config/config.docker.toml /app/config.toml

WORKDIR /app
ENV CANDLE_SERVE_CONFIG=/app/config.toml
ENV RUST_LOG=candle_serve=info,tower_http=info

EXPOSE 8080
VOLUME ["/models"]

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8080/health || exit 1

ENTRYPOINT ["candle-serve"]
CMD ["serve"]
