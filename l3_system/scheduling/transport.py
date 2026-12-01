"""Bounded JSON request/reply over libzmq loopback TCP for the local C fixture."""
import ctypes as ct
from ctypes.util import find_library
import json
import socket
import sys


MAX_FRAME = 16_384


class TransportError(RuntimeError):
    pass


class TransportTimeout(TransportError):
    pass


class ZmqEndpoint:
    """One process, one socket. Close and reconnect after a request times out."""

    def __init__(self, *, server, timeout_ms, address=None, max_frame=MAX_FRAME):
        if type(timeout_ms) is not int or not 0 < timeout_ms <= 60_000:
            raise ValueError("timeout_ms must be between 1 and 60000")
        if not server and (address is None or not address.startswith("tcp://127.0.0.1:")):
            raise ValueError("Client address must use IPv4 loopback")
        library = find_library("zmq")
        if not library:
            raise TransportError("libzmq is missing")
        if type(max_frame) is not int or not 0 < max_frame <= 1_048_576:
            raise ValueError("max_frame must be between 1 and 1048576")
        self.max_frame = max_frame
        self.lib = ct.CDLL(library)
        pointer, number, string = ct.c_void_p, ct.c_int, ct.c_char_p
        signatures = {
            "ctx_new": (pointer,), "ctx_term": (number, pointer),
            "socket": (pointer, pointer, number), "close": (number, pointer),
            "bind": (number, pointer, string), "connect": (number, pointer, string),
            "setsockopt": (number, pointer, number, pointer, ct.c_size_t),
            "send": (number, pointer, string, ct.c_size_t, number),
            "recv": (number, pointer, pointer, ct.c_size_t, number),
            "errno": (number,), "strerror": (string, number),
        }
        for name, (result, *arguments) in signatures.items():
            function = getattr(self.lib, f"zmq_{name}")
            function.restype = result
            function.argtypes = arguments
        self.context = self.lib.zmq_ctx_new()
        if not self.context:
            raise TransportError("Could not create ZeroMQ context")
        self.socket = self.lib.zmq_socket(self.context, 4 if server else 3)
        try:
            if not self.socket:
                raise TransportError("Could not create ZeroMQ socket")
            # libzmq socket option constants: LINGER, RCVTIMEO, SNDTIMEO.
            for option, value in ((17, 0), (27, timeout_ms), (28, timeout_ms)):
                setting = ct.c_int(value)
                self._check(self.lib.zmq_setsockopt(
                    self.socket, option, ct.byref(setting), ct.sizeof(setting)))
            max_frame = ct.c_int64(self.max_frame)
            self._check(self.lib.zmq_setsockopt(
                self.socket, 22, ct.byref(max_frame), ct.sizeof(max_frame)))  # ZMQ_MAXMSGSIZE
            if server:
                with socket.socket() as listener:
                    listener.bind(("127.0.0.1", 0))
                    listener.listen()
                    port = listener.getsockname()[1]
                    # ZMQ_USE_FD adopts a prebound loopback listener. The wildcard
                    # describes the libzmq endpoint and does not bind a second socket.
                    fd = ct.c_int(listener.fileno())
                    self._check(self.lib.zmq_setsockopt(
                        self.socket, 89, ct.byref(fd), ct.sizeof(fd)))
                    self._check(self.lib.zmq_bind(self.socket, f"tcp://*:{port}".encode()))
                    listener.detach()
                address = f"tcp://127.0.0.1:{port}"
            else:
                self._check(self.lib.zmq_connect(self.socket, address.encode()))
            self.address = address
        except BaseException:
            self.close()
            raise

    def _check(self, result):
        if result == -1:
            errno = self.lib.zmq_errno()
            raise TransportError(self.lib.zmq_strerror(errno).decode())
        return result

    def send(self, message):
        data = json.dumps(message, allow_nan=False).encode()
        if len(data) > self.max_frame:
            raise TransportError("Frame exceeds maximum size")
        self._check(self.lib.zmq_send(self.socket, data, len(data), 0))

    def receive(self):
        buffer = ct.create_string_buffer(self.max_frame)
        size = self._check(self.lib.zmq_recv(self.socket, buffer, self.max_frame, 0))
        if size > self.max_frame:
            raise TransportError("Frame exceeds maximum size")
        try:
            message = json.loads(buffer.raw[:size])
            json.dumps(message, allow_nan=False)
        except (ValueError, RecursionError) as error:
            raise TransportError("Invalid JSON frame") from error
        if not isinstance(message, dict):
            raise TransportError("Expected JSON object")
        return message

    def close(self):
        if self.socket:
            self.lib.zmq_close(self.socket)
            self.socket = None
        if self.context:
            self.lib.zmq_ctx_term(self.context)
            self.context = None

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self.close()


class ZmqRouterEndpoint:
    """ROUTER endpoint for a process-local or loopback request/reply broker.

    Each received frame is paired with the DEALER identity that sent it. The
    caller must route the response back to that identity. This avoids the
    strict send/receive state machine of REQ/REP when clients disconnect.
    """

    def __init__(self, *, timeout_ms=100, max_frame=MAX_FRAME, context=None, inproc_address=None):
        try:
            import zmq
        except ImportError as error:
            raise TransportError("pyzmq is required for ROUTER/DEALER transport") from error
        if type(timeout_ms) is not int or not 0 < timeout_ms <= 60_000:
            raise ValueError("timeout_ms must be between 1 and 60000")
        if type(max_frame) is not int or not 0 < max_frame <= 1_048_576:
            raise ValueError("max_frame must be between 1 and 1048576")
        if (context is None) != (inproc_address is None) or (
            inproc_address is not None and (not isinstance(inproc_address, str)
                                            or not inproc_address.startswith("inproc://"))
        ):
            raise ValueError("An in-process ROUTER requires a shared context and an inproc address")
        if inproc_address is None and sys.platform == "linux":
            try:
                socket.if_nameindex()
            except PermissionError as error:
                raise TransportError("Cross-process ZeroMQ TCP requires permission to enumerate local interfaces") from error
        self.zmq = zmq
        self.max_frame = max_frame
        self.owns_context = context is None
        self.context = zmq.Context() if self.owns_context else context
        self.socket = None
        try:
            self.socket = self.context.socket(zmq.ROUTER)
            self.socket.setsockopt(zmq.LINGER, 0)
            self.socket.setsockopt(zmq.RCVTIMEO, timeout_ms)
            self.socket.setsockopt(zmq.SNDTIMEO, timeout_ms)
            self.socket.setsockopt(zmq.MAXMSGSIZE, max_frame)
            self.socket.setsockopt(zmq.ROUTER_MANDATORY, 1)
            self.socket.bind(inproc_address or "tcp://127.0.0.1:*")
            self.address = self.socket.getsockopt(zmq.LAST_ENDPOINT).decode("ascii")
        except BaseException:
            self.close()
            raise

    def receive(self):
        try:
            frames = self.socket.recv_multipart()
        except self.zmq.Again as error:
            raise TransportTimeout("ZeroMQ ROUTER receive timed out") from error
        except self.zmq.ZMQError as error:
            raise TransportError(f"ZeroMQ ROUTER receive failed: {error}") from error
        if len(frames) != 2 or not frames[0]:
            raise TransportError("Expected [identity, JSON] ROUTER frames")
        identity, data = frames
        if len(data) > self.max_frame:
            raise TransportError("Frame exceeds maximum size")
        try:
            message = json.loads(data.decode("utf-8"))
            json.dumps(message, allow_nan=False)
        except (UnicodeDecodeError, ValueError, RecursionError) as error:
            raise TransportError("Invalid JSON frame") from error
        if not isinstance(message, dict):
            raise TransportError("Expected JSON object")
        return identity, message

    def send(self, identity, message):
        if not isinstance(identity, bytes) or not identity:
            raise ValueError("identity must be nonempty bytes")
        try:
            data = json.dumps(message, allow_nan=False, separators=(",", ":")).encode("utf-8")
        except (TypeError, ValueError, RecursionError) as error:
            raise TransportError("Message is not finite JSON") from error
        if len(data) > self.max_frame:
            raise TransportError("Frame exceeds maximum size")
        try:
            self.socket.send_multipart([identity, data])
        except self.zmq.Again as error:
            raise TransportTimeout("ZeroMQ ROUTER send timed out") from error
        except self.zmq.ZMQError as error:
            raise TransportError(f"ZeroMQ ROUTER send failed: {error}") from error

    def close(self):
        socket = getattr(self, "socket", None)
        if socket is not None:
            socket.close(linger=0)
            self.socket = None
        context = getattr(self, "context", None)
        if context is not None and self.owns_context:
            context.term()
        self.context = None

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self.close()


class ZmqDealerEndpoint:
    """One DEALER connection with a stable per-process identity."""

    def __init__(self, *, address, identity, timeout_ms=1000, max_frame=MAX_FRAME, context=None):
        try:
            import zmq
        except ImportError as error:
            raise TransportError("pyzmq is required for ROUTER/DEALER transport") from error
        prefix = "tcp://127.0.0.1:" if context is None else "inproc://"
        if (not isinstance(address, str) or not address.startswith(prefix)
                or not isinstance(identity, bytes) or not identity or len(identity) > 255):
            raise ValueError("An address matching the local transport and a nonempty identity are required")
        if type(timeout_ms) is not int or not 0 < timeout_ms <= 60_000:
            raise ValueError("timeout_ms must be between 1 and 60000")
        if type(max_frame) is not int or not 0 < max_frame <= 1_048_576:
            raise ValueError("max_frame must be between 1 and 1048576")
        self.zmq = zmq
        self.address = address
        self.identity = identity
        self.timeout_ms = timeout_ms
        self.max_frame = max_frame
        self.owns_context = context is None
        self.context = zmq.Context() if self.owns_context else context
        self.socket = None
        try:
            self.socket = self.context.socket(zmq.DEALER)
            self.socket.setsockopt(zmq.LINGER, 0)
            self.socket.setsockopt(zmq.IDENTITY, identity)
            self.socket.setsockopt(zmq.RCVTIMEO, timeout_ms)
            self.socket.setsockopt(zmq.SNDTIMEO, timeout_ms)
            self.socket.setsockopt(zmq.MAXMSGSIZE, max_frame)
            self.socket.connect(address)
        except BaseException:
            self.close()
            raise

    def send(self, message):
        try:
            data = json.dumps(message, allow_nan=False, separators=(",", ":")).encode("utf-8")
        except (TypeError, ValueError, RecursionError) as error:
            raise TransportError("Message is not finite JSON") from error
        if len(data) > self.max_frame:
            raise TransportError("Frame exceeds maximum size")
        try:
            self.socket.send(data)
        except self.zmq.Again as error:
            raise TransportTimeout("ZeroMQ DEALER send timed out") from error
        except self.zmq.ZMQError as error:
            raise TransportError(f"ZeroMQ DEALER send failed: {error}") from error

    def receive(self):
        try:
            data = self.socket.recv()
        except self.zmq.Again as error:
            raise TransportTimeout("ZeroMQ DEALER receive timed out") from error
        except self.zmq.ZMQError as error:
            raise TransportError(f"ZeroMQ DEALER receive failed: {error}") from error
        if len(data) > self.max_frame:
            raise TransportError("Frame exceeds maximum size")
        try:
            message = json.loads(data.decode("utf-8"))
            json.dumps(message, allow_nan=False)
        except (UnicodeDecodeError, ValueError, RecursionError) as error:
            raise TransportError("Invalid JSON frame") from error
        if not isinstance(message, dict):
            raise TransportError("Expected JSON object")
        return message

    def close(self):
        socket = getattr(self, "socket", None)
        if socket is not None:
            socket.close(linger=0)
            self.socket = None
        context = getattr(self, "context", None)
        if context is not None and self.owns_context:
            context.term()
        self.context = None

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self.close()
