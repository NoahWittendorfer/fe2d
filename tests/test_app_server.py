"""The application's local server: one calculation from input to export, cancelling, and refused requests."""
import http.client
import json
import threading
import time

import numpy as np
import pytest

from fe2d_app.server import Server
from test_app_model import project


@pytest.fixture(scope="module")
def server():
    s = Server(stay=True)
    threading.Thread(target=s.run, daemon=True).start()
    yield s
    s.shutdown()


def request(server, method, path, data=None, **headers):
    connection = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=60)
    connection.request(method, path, None if data is None else json.dumps(data), headers)
    answer = connection.getresponse()
    body = answer.read()
    return answer.status, json.loads(body) if answer.getheader("Content-Type") == "application/json" else body


def finish(server, wait=60):
    end = time.monotonic() + wait
    while time.monotonic() < end:
        _, status = request(server, "GET", "/api/status?from=0")
        if status["state"] != "running":
            return status
        time.sleep(0.05)
    raise TimeoutError


def test_page_and_catalogue(server):
    status, page = request(server, "GET", "/")
    assert status == 200 and b"<html" in page
    assert set(request(server, "GET", "/api/catalogue")[1]) == {"plate", "tapered", "hole", "bracket", "notched"}


def test_calculation_from_input_to_export(server):
    status, mesh = request(server, "POST", "/api/mesh", project("hole"))
    assert status == 200 and "hole" in mesh["edges"]
    status, answer = request(server, "POST", "/api/solve", project("hole"))
    result = finish(server)
    assert result["state"] == "done" and result["id"] == answer["id"] and result["count"] == 1
    n = len(result["mesh"]["nodes"])
    _, values = request(server, "GET", f"/api/frame?job={answer['id']}&i=0")
    assert np.frombuffer(values, np.float32).reshape(len(result["fields"]), n).shape == (7, n)
    status, file = request(server, "GET", f"/api/vtu?job={answer['id']}&i=0")
    assert status == 200 and b"displacement" in file and b"mises" in file
    assert request(server, "GET", f"/api/frame?job={answer['id'] + 1}&i=0")[0] == 404


def test_errors_reach_the_user(server):
    status, answer = request(server, "POST", "/api/mesh", project(shape={"L": 0}))
    assert status == 400 and "Length" in answer["error"]
    request(server, "POST", "/api/solve", project(edges={"right": {"type": "force", "Fx": 1}}))
    result = finish(server)
    assert result["state"] == "failed" and "Add a support" in result["error"]


def test_cancel_and_continue(server):
    edges = {"bottom": {"type": "clamped"}, "top": {"type": "displacement", "uy": 0.1}}
    request(server, "POST", "/api/solve", project("notched", "fracture", edges))
    assert request(server, "POST", "/api/mesh", project())[0] == 409
    request(server, "POST", "/api/cancel")
    assert finish(server)["state"] == "cancelled"
    request(server, "POST", "/api/solve", project())
    assert finish(server)["state"] == "done"


def test_other_web_pages_are_refused(server):
    assert request(server, "GET", "/api/status", Host="evil.example")[0] == 403
    assert request(server, "POST", "/api/cancel", Origin="https://evil.example")[0] == 403
    assert request(server, "GET", "/../server.py")[0] == 404
    assert request(server, "GET", "/..%2fserver.py")[0] == 404
