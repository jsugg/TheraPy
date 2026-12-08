# Deploying TheraPy

Start with the [setup and access restrictions](../README.md#before-you-start).
The app has no login. Compose publishes port 8000 on all interfaces by default;
use `127.0.0.1:8000:8000` for local access through a host-side proxy, or restrict
network access to your own devices. Tailscale Serve does not restrict the
separate Docker port publication.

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
docker CLI itself is wedged restarts OrbStack, then runs
`docker compose up -d`:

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
TheraPy's rate guard. On netcup, both public Caddy and owner-only Tailscale Serve
reach the app from `172.18.0.1`. The default `THERAPY_TRUSTED_PROXIES=172.18.0.1/32`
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

The stack defines one coturn service, `turn`, publishing port 3478 over UDP
and TCP. `make up` starts only `therapy`. Set `THERAPY_TURN_PASSWORD` in `.env`
to a private value, keep the default username `therapy`, then run:

```sh
make up
docker compose up -d turn
```

Repeat both commands after changing the password so the app and relay agree.
Without a password override, both use the public fallback `therapy-local`.
The app exposes the relay credentials to clients; a private TURN password
does not replace restricting access to the app and relay.

The browser uses `turn:<page-host>:3478`; the pipeline reaches the allocated
relay sockets on the Compose network. Allow access to host port 3478 only from your own devices,
including your phone over Tailscale. The relay allocation ports 49160–49200
stay inside the Compose network.

Verify the relay path from a client machine with the repository environment:

```sh
python scripts/verify_relay_connectivity.py --relay-only
python scripts/verify_relay_connectivity.py --server https://<machine>.<tailnet>.ts.net:8001 --relay-only
```

The first command targets `http://localhost:8000`. See the
[phone setup](../README.md#on-your-phone) for Tailscale HTTPS and installation.
