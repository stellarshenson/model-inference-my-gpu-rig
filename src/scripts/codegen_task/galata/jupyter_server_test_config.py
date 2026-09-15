"""Server configuration for the E30 benchmark screenshot (Galata). Test use only: no token, no XSRF check."""
import os

from jupyterlab.galata import configure_jupyter_server

configure_jupyter_server(c)

# configure_jupyter_server pins 8888 with port_retries = 0; `or` also covers an exported but empty variable
c.ServerApp.port = int(os.environ.get("JUPYTER_TEST_PORT") or "8890")
