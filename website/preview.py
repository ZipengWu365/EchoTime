"""Preview only the built website on loopback, without a directory index."""
from functools import partial
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
from pathlib import Path
import argparse

class Static(SimpleHTTPRequestHandler):
    def list_directory(self, path):
        return self.send_error(404)

    def end_headers(self):
        self.send_header("X-Robots-Tag","noindex, nofollow")
        self.send_header("Referrer-Policy","no-referrer")
        self.send_header("Cache-Control","no-store")
        super().end_headers()

    def send_head(self):
        if self.headers.get("Host","").split(":")[0] not in ("localhost","127.0.0.1"):
            return self.send_error(403)
        return super().send_head()

if __name__ == "__main__":
    args=argparse.ArgumentParser()
    args.add_argument("--port",type=int,default=8784)
    server=ThreadingHTTPServer(("127.0.0.1",args.parse_args().port),partial(Static,directory=str(Path(__file__).resolve().parent/"site")))
    print("http://127.0.0.1:%d/"%server.server_port,flush=True)
    server.serve_forever()
