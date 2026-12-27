#!/bin/sh
# Starts the forge-cli built for this system: Leopard (10.5) or Tiger (10.4).
# Uses the settings run-tests.sh found for this machine (tuned.env), except any
# that are already set in the environment.
D=$(cd "$(dirname "$0")" && pwd)
case "$(sw_vers -productVersion)" in 10.4*) V=10.4 ;; *) V=10.5 ;; esac
if [ -f "$D/tuned.env" ]; then
  while IFS='=' read -r k v; do
    case $k in FORGE_*) eval "[ -n \"\${$k+x}\" ]" || export "$k=$v" ;; esac
  done < "$D/tuned.env"
fi
exec "$D/bin-$V/forge-cli" "$@"
