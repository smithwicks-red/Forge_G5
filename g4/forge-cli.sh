#!/bin/sh
# Starts the forge-cli built for this system: Leopard (10.5) or Tiger (10.4).
D=$(cd "$(dirname "$0")" && pwd)
case "$(sw_vers -productVersion)" in 10.4*) V=10.4 ;; *) V=10.5 ;; esac
exec "$D/bin-$V/forge-cli" "$@"
