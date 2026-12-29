#!/bin/sh
# Nginx entrypoint: on the very first start there is no deploy/state/active.conf
# yet, so serve blue (the default of crediscore.deploy.blue_green).
set -eu
STATE=/etc/nginx/state/active.conf
if [ ! -f "$STATE" ]; then
    printf '%s\n' \
        '# Default written by deploy/nginx/start.sh (first start): blue.' \
        'upstream crediscore_active {' \
        '    server api-blue:8000;' \
        '}' > "$STATE"
fi
exec nginx -g 'daemon off;'
