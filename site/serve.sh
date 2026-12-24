#!/bin/bash
# Bean Blobs on localhost (works offline): builds index.html and serves it on http://localhost:4319
cd "$(dirname "$0")"
python3 build.py
exec python3 - <<'PY'
import functools, http.server, socket, threading
H = functools.partial(http.server.SimpleHTTPRequestHandler, directory=".")
class V6(http.server.ThreadingHTTPServer):
    address_family = socket.AF_INET6
servers = [http.server.ThreadingHTTPServer(("127.0.0.1", 4319), H)]
try: servers.append(V6(("::1", 4319), H))
except OSError: pass
for s in servers[1:]: threading.Thread(target=s.serve_forever, daemon=True).start()
print("Bean Blobs: http://localhost:4319", flush=True)
servers[0].serve_forever()
PY
