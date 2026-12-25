"""Runs calculations in a separate process, so that the window stays responsive and a run can be cancelled."""
import multiprocessing as mp
import threading
import time


def _worker(connection):
    """Loop of the calculation process: receives (task, project), answers with (kind, data) until ("end", ...)"""
    import os
    for name in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(name, "2")
    from . import model

    def emit(kind, **data):
        if "values" in data:
            data["values"] = data["values"].tobytes()
        connection.send((kind, data))

    while True:
        try:
            task, project = connection.recv()
        except (EOFError, KeyboardInterrupt):
            return
        try:
            if task == "mesh":
                emit("mesh", mesh=model.describe_mesh(*model.build_mesh(project)))
            else:
                model.solve(project, emit)
            emit("end", error=None)
        except model.InputError as error:
            emit("end", error=str(error))
        except Exception as error:                                  # shown in the window instead of a silent stop
            emit("end", error=f"The calculation failed ({type(error).__name__}: {error}).")


class Busy(Exception):
    pass


class Engine:
    def __init__(self):
        self.lock = threading.Lock()                                # one task at a time
        self.process = self.connection = None
        self.job, self.count = None, 0
        self._start()

    def _start(self):
        context = mp.get_context("spawn")
        self.connection, other = context.Pipe()
        self.process = context.Process(target=_worker, args=(other,), daemon=True)
        self.process.start()
        other.close()

    def _run(self, task, project, receive):
        """Send the task and pass every answer to receive(kind, data); returns the error message or None"""
        if not self.process.is_alive():
            self._start()
        try:
            self.connection.send((task, project))
            while True:
                kind, data = self.connection.recv()
                if kind == "end":
                    return data["error"]
                receive(kind, data)
        except (EOFError, OSError):
            return "The calculation process ended unexpectedly. The model may need more memory than available."

    def mesh(self, project):
        """Mesh for the preview, or raises ValueError with the message for the user"""
        if not self.lock.acquire(timeout=0.05):
            raise Busy
        try:
            answer = {}
            error = self._run("mesh", project, lambda kind, data: answer.update(data))
        finally:
            self.lock.release()
        if error:
            raise ValueError(error)
        return answer["mesh"]

    def solve(self, project):
        if not self.lock.acquire(timeout=2):
            raise Busy
        self.count += 1
        job = self.job = dict(id=self.count, state="running", progress="Starting", fraction=None, mesh=None, fields=None,
                              frames=[], values=[], notes=[], error=None, start=time.perf_counter(), seconds=0.0)

        def receive(kind, data):
            if kind == "frame":
                job["values"].append(data.pop("values"))
                job["frames"].append(data)                          # after the values: a listed frame can be fetched
            elif kind == "mesh":
                job.update(data)
            elif kind == "note":
                job["notes"].append(data)
            else:
                job["progress"], job["fraction"] = data["text"], data.get("fraction")

        def work():
            try:
                error = self._run("solve", project, receive)
                job["seconds"] = time.perf_counter() - job["start"]
                if job["state"] == "running":
                    job["error"], job["state"] = error, "failed" if error else "done"
            finally:
                self.lock.release()

        threading.Thread(target=work, daemon=True).start()
        return job["id"]

    def status(self, first, mesh=True):
        """State of the current job with the frames from number `first` on, and the mesh if wanted"""
        job = self.job
        if job is None:
            return dict(id=None, state="idle")
        state = job["state"]                                        # read before the frames: "done" means complete
        out = {key: job[key] for key in ("id", "progress", "fraction", "fields", "notes", "error")}
        seconds = time.perf_counter() - job["start"] if state == "running" else job["seconds"]
        out |= dict(state=state, seconds=seconds, frames=job["frames"][first:], count=len(job["frames"]))
        if mesh:
            out |= dict(mesh=job["mesh"], monitor=job.get("monitor"), direction=job.get("direction"))
        return out

    def cancel(self):
        job = self.job
        if job and job["state"] == "running":
            job["state"] = "cancelled"
            self.process.terminate()                                # _run sees the closed pipe
            self.process.join(5)

    def close(self):
        if self.process.is_alive():
            self.process.terminate()
