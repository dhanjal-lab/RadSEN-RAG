import http.server
import socketserver
import os

PORT = 8080
DIRECTORY = "."

class Handler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=DIRECTORY, **kwargs)

    def list_directory(self, path):
        # Disable directory listing
        self.send_error(403, "Directory listing is disabled")
        return None

    def send_header(self, keyword, value):
        # Suppress Last-Modified to fix Finding F14
        if keyword.lower() == 'last-modified':
            return
        super().send_header(keyword, value)

class MyTCPServer(socketserver.TCPServer):
    allow_reuse_address = True

with MyTCPServer(("", PORT), Handler) as httpd:
    print(f"Serving HTTP on 0.0.0.0 port {PORT} (http://0.0.0.0:{PORT}/) ...")
    httpd.serve_forever()
