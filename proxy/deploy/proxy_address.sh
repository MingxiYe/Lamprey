#!/bin/bash
# A dedicated address for the teacher proxy on its host, so a task sandbox reaches the proxy and nothing else
# on the host. harbor's egress sidecar lets a sandbox reach the adapter's HOST on every port; with the agent pointed at
# http://$ADDR:<port>/t/<trial>, that host is $ADDR. This script
#   - adds $ADDR/32 to the loopback interface (an address only this machine has; not routed on the LAN), and
#   - lets new TCP connections from a docker bridge (docker0, br-*) to $ADDR through only on $PORTS (one or more ports,
#     one per proxy listener) and refuses the rest.
# Connections to any other address of the host are not touched, so no other container on the machine is affected.
# Holds until the next reboot.
#
#   sudo env PORTS="18400 18401 18402" bash proxy_address.sh apply   # add the address and the rules (again: replaces
#                                         # the rules); PORTS defaults to 18400
#   sudo bash proxy_address.sh show
#   sudo bash proxy_address.sh remove
#   bash proxy_address.sh check IMAGE     # no sudo: from a throwaway container on a new docker network, try the proxy
#                                         # ports, sshd and EXTRA_PORTS on $ADDR. After apply: only $PORTS open.
set -euo pipefail
ADDR=${ADDR:-10.255.18.1}
PORTS=${PORTS:-${PORT:-18400}}
EXTRA_PORTS=${EXTRA_PORTS:-}   # other host services that must stay closed to sandboxes (checked by `check`)
CHAIN=LAMPREY-TEACHER-PROXY
IFACES="docker0 br-+"

case ${1:-} in
apply)
  ip -4 -o addr show dev lo | grep -q " $ADDR/32 " || ip addr add "$ADDR/32" dev lo
  iptables -N $CHAIN 2>/dev/null || iptables -F $CHAIN
  iptables -A $CHAIN -m conntrack --ctstate ESTABLISHED,RELATED -j RETURN
  for P in $PORTS; do iptables -A $CHAIN -p tcp --dport "$P" -j RETURN; done
  iptables -A $CHAIN -p tcp -j REJECT --reject-with tcp-reset
  iptables -A $CHAIN -j REJECT
  for IF in $IFACES; do
    iptables -C INPUT -i $IF -d "$ADDR" -j $CHAIN > /dev/null 2>&1 || iptables -I INPUT 1 -i $IF -d "$ADDR" -j $CHAIN
  done
  ip -4 -o addr show dev lo | grep " $ADDR/"
  iptables -S INPUT | grep -- "-j $CHAIN"
  iptables -S $CHAIN
  ;;
show)
  ip -4 -o addr show dev lo | grep " $ADDR/" || echo "$ADDR is not on lo"
  iptables -S INPUT | grep -- "-j $CHAIN" || echo "INPUT does not jump to $CHAIN"
  iptables -L $CHAIN -v -n --line-numbers 2>/dev/null || true
  ;;
remove)
  for IF in $IFACES; do
    while iptables -C INPUT -i $IF -d "$ADDR" -j $CHAIN > /dev/null 2>&1; do iptables -D INPUT -i $IF -d "$ADDR" -j $CHAIN; done
  done
  iptables -F $CHAIN 2>/dev/null || true
  iptables -X $CHAIN 2>/dev/null || true
  ip addr del "$ADDR/32" dev lo 2>/dev/null || true
  echo "removed"
  ;;
check)
  IMG=${2:?usage: proxy_address.sh check IMAGE (any local image with bash)}
  NET=lamprey-proxycheck-$$
  docker network create "$NET" > /dev/null
  trap 'docker network rm "$NET" > /dev/null 2>&1 || true' EXIT
  docker run --rm --pull=never --network "$NET" --entrypoint bash "$IMG" -c "
    for p in $PORTS 22 $EXTRA_PORTS; do
      if timeout 3 bash -c \"</dev/tcp/$ADDR/\$p\" 2>/dev/null; then echo \"$ADDR:\$p open\"
      else echo \"$ADDR:\$p refused or closed\"; fi
    done"
  ;;
*)
  echo "usage: $0 apply|show|remove|check IMAGE" >&2
  exit 2
  ;;
esac
