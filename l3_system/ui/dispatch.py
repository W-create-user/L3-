"""Run native simulation work on the main thread; HTTP stays on other threads."""
from queue import Empty, Queue
from threading import Event, current_thread, main_thread


class WorkReceipt:
    def __init__(self):
        self.done = Event()
        self.error = None

    def join(self, timeout=None):
        self.done.wait(timeout)

    def is_alive(self):
        return not self.done.is_set()


class MainThreadDispatcher:
    def __init__(self):
        self.queue = Queue()

    def submit(self, work):
        receipt = WorkReceipt()
        self.queue.put((work, receipt))
        return receipt

    def run_once(self, timeout=0.25):
        if current_thread() is not main_thread():
            raise RuntimeError('Native simulation dispatcher must run on the main thread')
        try:
            work, receipt = self.queue.get(timeout=timeout)
        except Empty:
            return False
        try:
            work()
        except Exception as exc:
            # The console records the failure and enters takeover.
            receipt.error = exc
        finally:
            receipt.done.set()
            self.queue.task_done()
        return True
