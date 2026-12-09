# One-sided TURN topology lane

Run from the host; do not run this lane inside the product container:

```sh
uv run pytest tests/suites/topology/ -q
```

Pytest starts the fixed, non-product Compose project
`therapy-turn-path`. The project publishes no ports and has two isolated,
internal bridge networks:

- `server-probe` is attached only to `server_net`.
- `client-probe` is attached only to `client_net`.
- `turn-edge` is attached only to `client_net` and forwards UDP and TCP to
  coturn.
- coturn is the only dual-homed service. Its client-facing control socket
  creates relay allocations whose relay address is on `server_net`.

The probes signal by atomically writing complete SDP JSON documents to a named
volume. That file exchange cannot route IP packets between the peer networks.
The bridges reserve `172.31.250.0/28` and `172.31.250.16/28` so coturn can
advertise a deterministic server-facing relay address; an overlap with an
existing Docker network fails project startup rather than weakening isolation.

## Controls

- **Positive:** the offerer has only the test TURN server, selects a relay
  candidate, completes ICE/DTLS/SCTP/DCEP, sends every ordered chunk and final
  checksum, and receives every acknowledgement and checksum reply.
- **Negative:** removing the offerer's TURN configuration leaves both peers
  host-only and unable to connect across the disjoint bridges within six
  seconds.
- **Guard:** Docker inspection proves the probes share no network, coturn alone
  joins both, and the positive offerer's nominated local candidate is `relay`.
- **TURN edge:** the client can use `turn-edge` for UDP or TCP TURN control.
  An atomic JSON control file can block either transport, delay UDP datagrams
  or a TCP connection's upstream opening, stall either direction after a
  timer, or cut encrypted TURN ChannelData after a packet count. Atomic status
  JSON records the active revision and traffic counters used as transport
  evidence.

## Real-browser profiles

The default project remains the two Python peers above. Two explicit profiles
add a real Chromium peer running the shipped shell and `app.js`:

- `pwa` runs `therapy-app` in test mode with its own `pwa-data` volume,
  `pwa-proxy` as a fixed-upstream HTTP-only bridge, and `pwa-browser` as the
  exit-code service.
- `pwa-message` uses a separate `pwa-message-data` volume and exit-code service.
  Test mode deliberately has no speech recognizer, so its application launcher
  emits one deterministic transcript only when a complete buffered turn reaches
  the existing test speech boundary. The real data channel, pipeline,
  persistence, dedupe, and acknowledgement path remain in place.

The browser and application services each join exactly one peer network.
Chromium routes shell and same-origin HTTP requests through the narrow proxy,
but its WebRTC sockets resolve `turn-edge` directly on `client_net`. Runtime
Docker inspection in both browser modules proves the peers share no network,
the proxy joins exactly the two HTTP sides, and the selected browser candidate
is relayed. No product ports are published.

Run the connection profile with its own disposable project:

```sh
docker compose -p therapy-pwa-turn -f tests/suites/topology/compose.yaml --profile pwa up \
  --build --abort-on-container-exit --exit-code-from pwa-browser
docker compose -p therapy-pwa-turn -f tests/suites/topology/compose.yaml --profile pwa down \
  -v --remove-orphans
```

Run durable voice delivery separately:

```sh
docker compose -p therapy-pwa-delivery -f tests/suites/topology/compose.yaml \
  --profile pwa-message up --build --abort-on-container-exit \
  --exit-code-from pwa-message-browser
docker compose -p therapy-pwa-delivery -f tests/suites/topology/compose.yaml \
  --profile pwa-message down -v --remove-orphans
```

## Phase-B measurements

The encrypted cutoff preserves TURN-encapsulated ICE/STUN packets but cannot
inspect DTLS plaintext. The following aiortc 1.14.0 calibration sweep was run on
2026-07-25; every row kept ICE `completed` and the offerer channel `connecting`:

| Cutoff | Encrypted seen/dropped | DTLS | SCTP |
| ---: | ---: | --- | --- |
| 0 | 4/4 | connecting | new |
| 1 | 8/7 | connecting | new |
| 2 | 9/7 | connecting | new |
| 3 | 12/9 | connected | connecting |
| 4 | 9/5 | connected | connecting |
| 5 | 10/5 | connected | connecting |
| 6 | 11/5 | connected | connecting |
| 7 | 12/5 | connected | connecting |
| 8 | 13/5 | connected | connected |

Cutoff 8 then reproduced the strongest signature in three consecutive
calibration runs: ICE, DTLS, and SCTP remained connected while DCEP never
opened. The edge cannot identify SCTP or DCEP inside DTLS; this is a
packet-boundary approximation, not plaintext-selective filtering.

For a total bidirectional UDP stall triggered only after both peers reported an
open channel, the two required consecutive full-lane runs observed these
latencies from active control revision to the first terminal transition:

| Full-lane run | Offerer | Answerer |
| ---: | ---: | ---: |
| 1 | 29.746 s | 30.439 s |
| 2 | 33.229 s | 32.748 s |

These values match aioice consent expiry rather than an indefinite half-open.

## Gates

```sh
uv run ruff check tests/suites/topology/
uv run ruff format --check tests/suites/topology/
uv run pyright tests/suites/topology/
uv run pytest tests/suites/topology/ -q
```

The session fixture runs the equivalent of the following teardown in a
`finally` block, including after failures:

```sh
docker compose -p therapy-turn-path \
  -f tests/suites/topology/compose.yaml down -v --remove-orphans
```

Docker/Compose absence produces a clean pytest skip. All signaling data lives
in the named volume removed by `down -v`.
