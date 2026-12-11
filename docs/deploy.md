# Deploying TheraPy

Start with the [setup and access restrictions](../README.md#before-you-start).
Compose publishes the app's port 8000 on `127.0.0.1` only; reach it from other
devices through a host-side proxy such as Tailscale Serve. The two TURN relays
publish ports 3478 and 3479 on all interfaces.

## Running unattended

The containers and app watchdog recover automatically. Host-level recovery
requires running the separate supervisor below.

**Containers.** Every service in the stack restarts automatically
(`unless-stopped`) and has a memory cap (`mem_limit`). Runaway memory
OOM-kills one container, which the restart policy heals, instead of exhausting
the Docker VM. A wedged VM hangs the docker CLI and every port-forward with it.

**Inside the app container.** uvicorn runs under a watchdog that restarts it
when health probes show the event loop has hung, and the compose healthcheck
shows liveness in `docker compose ps`. A new WebRTC connection replaces the
previous pipeline: v1 is single-user, and stacked pipelines are how the
container used to run out of memory.

**On the host.** For a wedged Docker VM, which nothing inside Docker can fix,
`scripts/hostwatch.py` probes `/health`, restarts the container, and when the
docker CLI itself is wedged restarts OrbStack, then brings the stack back up
through `scripts/ensure_turn_password.py`:

```sh
python3 scripts/hostwatch.py
```

The default recovery commands target OrbStack on macOS. The script requires
Python 3.12 or later. Adapt its provider restart commands before using it
with another Docker host; they do not restart a Linux Docker daemon.

The PWA shell also degrades gracefully: service-worker fetches time out after
8 s and fall back to the cached shell.

## Reverse-proxy deployments

The server launcher (`python -m therapy.server`) leaves client IP forwarding to
TheraPy's rate guard. When both a public Caddy and an owner-only Tailscale Serve
reach the app from `172.18.0.1`, the default `THERAPY_TRUSTED_PROXIES=172.18.0.1/32`
trusts that exact peer and uses the last address the proxy supplies in
`X-Forwarded-For`. For another deployment, set the actual app-facing proxy IP
or set `THERAPY_TRUSTED_PROXIES=` for direct-only serving. When launching Uvicorn
manually, pass `--no-proxy-headers`.

Caddy's public listener must reject `/api/data` and `/api/data/*`. Keep those
routes on the owner-only path. Each ingress must overwrite incoming
`X-Forwarded-For` or append the actual client IP as its last hop, and set
`X-Forwarded-Proto` from its own connection. Stream request bodies to TheraPy
so its upload deadlines apply during receipt. Serve HSTS at the TLS edge.

Caddy strips the upstream `Connection: close` header. Enable
`enable_full_duplex` in the Caddy listener's `servers` options so HTTP/1
can receive an early response while the client is still uploading. In the
app's `reverse_proxy` block, set the upstream `Expect: 100-continue` wait
and close the downstream HTTP/1 connection when TheraPy cut off an upload
with a 408 or 413. TheraPy marks those replies with `X-Therapy-Upload-Cut`;
HTTP/2 and HTTP/3 must not carry `Connection`.

```caddyfile
transport http {
    expect_continue_timeout 2s
}
header_down -X-Therapy-Upload-Cut
@upload_cut {
    status 408 413
    header X-Therapy-Upload-Cut 1
}
handle_response @upload_cut {
    @downstream_http1 expression {http.request.proto}.startsWith("HTTP/1.")
    header @downstream_http1 Connection close
    copy_response
}
```

Caddy can emit its own interim 100 before a final 413. TheraPy rejects an
oversized declaration before reading the body.

## Phone voice relay

The stack defines two coturn services, `turn` and `turn2`, publishing ports
3478 and 3479 over UDP and TCP. `make up` starts them with the app. The first
time it runs, it writes a private `THERAPY_TURN_PASSWORD` to `.env`, replacing
the sample fallback `therapy-local`; keep the default username `therapy`. Run
`make up` once before any direct `docker compose` command, which fails without
that password. The app exposes the relay credentials to clients; a private TURN
password does not replace restricting access to the app and relays.

The browser uses `turn:<page-host>:3478`; the pipeline reaches the allocated
relay sockets on the Compose network. Allow access to host ports 3478 and 3479 only from your own devices,
including your phone over Tailscale. The relay allocation ports 49160–49200
stay inside the Compose network.

Verify the relay path from a client machine with the repository environment:

```sh
python scripts/verify_relay_connectivity.py --relay-only
python scripts/verify_relay_connectivity.py --server https://<machine>.<tailnet>.ts.net:8001 --relay-only
```

The first command targets `http://localhost:8000`. See the
[phone setup](../README.md#on-your-phone) for Tailscale HTTPS and installation.
