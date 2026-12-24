#!/bin/bash
# Bean Peaks on localhost (works offline): builds index.html and serves it on http://localhost:4320
cd "$(dirname "$0")"
python3 build.py
exec python3 - <<'PY'
import functools, http.server, socket, threading
H = functools.partial(http.server.SimpleHTTPRequestHandler, directory=".")
class V6(http.server.ThreadingHTTPServer):
    address_family = socket.AF_INET6
servers = [http.server.ThreadingHTTPServer(("127.0.0.1", 4320), H)]
try: servers.append(V6(("::1", 4320), H))
except OSError: pass
for s in servers[1:]: threading.Thread(target=s.serve_forever, daemon=True).start()
print("Bean Peaks: http://localhost:4320", flush=True)
servers[0].serve_forever()
PY
