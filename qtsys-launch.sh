#!/usr/bin/env bash
# Clickable launcher for the QTSYS trading terminal.
# Picks the first free port (8001 default, else 8011/8021/8031),
# opens the terminal UI in the browser once healthy, then runs the
# server in the foreground. Close this window (or Ctrl+C) to stop it.
set -u
cd "$(dirname "$(readlink -f "$0")")"

port_free() { ! (exec 3<>"/dev/tcp/127.0.0.1/$1") 2>/dev/null; }

PORT=""
for p in "${QTSYS_PORT:-8001}" 8011 8021 8031; do
    if port_free "$p"; then PORT="$p"; break; fi
done
if [ -z "$PORT" ]; then
    echo "No free port found (tried 8001/8011/8021/8031). Is a server already running?"
    read -rp "Press Enter to close..." _
    exit 1
fi

URL="http://127.0.0.1:$PORT/"
echo "==> Starting QTSYS on $URL   (close this window to stop)"

# Open the browser once the server answers, in the background.
(
    for _ in $(seq 1 60); do
        code=$(curl -s -o /dev/null -w "%{http_code}" "$URL" 2>/dev/null)
        if [ "$code" = "200" ] || [ "$code" = "302" ]; then
            xdg-open "$URL" >/dev/null 2>&1 &
            echo "==> UI opened in browser: $URL"
            break
        fi
        sleep 1
    done
) &

# Foreground server: its logs stream here; window close = SIGHUP = stop.
QTSYS_PORT="$PORT" exec ./start.sh
