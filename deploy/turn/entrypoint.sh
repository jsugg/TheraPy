#!/bin/sh
# Starts coturn with peer filtering. The relay is reachable from the internet,
# so without this anyone holding the shared credentials could use it to reach
# the host's private networks: the tailnet, VM bridges, cloud metadata, other
# containers. The one private range kept open is the relay's own compose
# network, where the pipeline's ICE candidates live. Docker picks that subnet
# per host, so it is read from the routing table at start rather than pinned.
set -eu

case "${THERAPY_TURN_PASSWORD:-}" in
  "") echo "turn-entrypoint: missing TURN credential" >&2; exit 1 ;;
  therapy-local) echo "turn-entrypoint: refusing the public sample TURN credential" >&2; exit 1 ;;
esac

user_seen=
for arg do
  case "$arg" in
    --user=*)
      if [ -n "$user_seen" ] || [ "$arg" != "--user=therapy:$THERAPY_TURN_PASSWORD" ]; then
        echo "turn-entrypoint: relay user disagrees with the expected TURN credential" >&2
        exit 1
      fi
      user_seen=1
      ;;
  esac
done
if [ -z "$user_seen" ]; then
  echo "turn-entrypoint: missing relay user credential" >&2
  exit 1
fi

# One octet of a little-endian hex word from /proc/net/route.
octet() {
  echo $((0x$(printf '%s' "$1" | cut -c "$2-$(($2 + 1))")))
}

read -r dest mask <<EOF
$(awk '$1 == "eth0" && $3 == "00000000" && $2 != "00000000" { print $2, $8; exit }' /proc/net/route)
EOF
if [ -z "${dest:-}" ] || [ -z "${mask:-}" ]; then
  echo "turn-entrypoint: no on-link eth0 route; refusing to start unfiltered" >&2
  exit 1
fi

first=
last=
for pos in 7 5 3 1; do
  d=$(octet "$dest" "$pos")
  m=$(octet "$mask" "$pos")
  first="$first${first:+.}$d"
  last="$last${last:+.}$((d + 255 - m))"
done
echo "turn-entrypoint: peers allowed on compose network $first-$last" >&2

# coturn lets an allowed range override a denied one.
exec docker-entrypoint.sh "$@" \
  --no-multicast-peers \
  --denied-peer-ip=0.0.0.0-0.255.255.255 \
  --denied-peer-ip=10.0.0.0-10.255.255.255 \
  --denied-peer-ip=100.64.0.0-100.127.255.255 \
  --denied-peer-ip=127.0.0.0-127.255.255.255 \
  --denied-peer-ip=169.254.0.0-169.254.255.255 \
  --denied-peer-ip=172.16.0.0-172.31.255.255 \
  --denied-peer-ip=192.0.0.0-192.0.0.255 \
  --denied-peer-ip=192.0.2.0-192.0.2.255 \
  --denied-peer-ip=192.88.99.0-192.88.99.255 \
  --denied-peer-ip=192.168.0.0-192.168.255.255 \
  --denied-peer-ip=198.18.0.0-198.19.255.255 \
  --denied-peer-ip=198.51.100.0-198.51.100.255 \
  --denied-peer-ip=203.0.113.0-203.0.113.255 \
  --denied-peer-ip=240.0.0.0-255.255.255.255 \
  --denied-peer-ip=::1 \
  --denied-peer-ip=64:ff9b::-64:ff9b::ffff:ffff \
  --denied-peer-ip=::ffff:0.0.0.0-::ffff:255.255.255.255 \
  --denied-peer-ip=100::-100::ffff:ffff:ffff:ffff \
  --denied-peer-ip=2001::-2001:1ff:ffff:ffff:ffff:ffff:ffff:ffff \
  --denied-peer-ip=2002::-2002:ffff:ffff:ffff:ffff:ffff:ffff:ffff \
  --denied-peer-ip=fc00::-fdff:ffff:ffff:ffff:ffff:ffff:ffff:ffff \
  --denied-peer-ip=fe80::-febf:ffff:ffff:ffff:ffff:ffff:ffff:ffff \
  --allowed-peer-ip="$first-$last"
