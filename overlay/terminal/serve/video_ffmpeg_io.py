"""Bounded, cancellable subprocess pipes for native video decoder/encoder workers.

No shell, no inherited stdin, no unbounded communicate()/log capture. The reader
threads also work on Windows, where selectors cannot wait on subprocess pipes.
Only trusted program names/options may reach this internal module.
"""
from __future__ import annotations

import queue
import re
import subprocess
import threading
import time

from serve.video_contract import VideoError

_EOF = object()
_SHOW = re.compile(rb"\[Parsed_showinfo_\d+ @ [^\]]+\]\s*(.*)")
_BASE = re.compile(rb"config in time_base:\s*(\d+)/(\d+),")
_FRAME = re.compile(rb"\bn:\s*(\d+)\s+pts:\s*(-?\d+)\b.*?\bfmt:rgb24\b.*?\bs:(\d+)x(\d+)\b")


class Cancellation:
    """Combine caller, scope/lease and decoder lifetime events (is_set protocol)."""
    def __init__(self, *events):
        self.events = tuple(event for event in events if event is not None)

    def is_set(self):
        return any(event.is_set() for event in self.events)

    def check(self):
        if self.is_set():
            raise VideoError("video_cancelled", "video operation cancelled")


class Child:
    """Single owned process; bounded stdout and optional showinfo event queues.

    A watchdog kills the process even if the downstream consumer is paused.
    The enclosing generator/context manager must still be closed to join threads.
    FFmpeg diagnostics are never returned to the client (may contain local paths).
    """
    def __init__(self, argv, *, cancel, deadline, input_path=None, showinfo=False, encoder=False):
        if encoder and (input_path is not None or showinfo):
            raise ValueError("encoder requires exclusive piped input")
        self.cancel, self.deadline, self.showinfo = cancel, deadline, showinfo
        self.encoder = encoder
        self.stop = threading.Event()
        self.stdout = queue.Queue(maxsize=8)   # 512 KiB read-ahead, independent of duration
        self.events = queue.Queue(maxsize=32)
        self.buffer = bytearray()
        self.out_eof = False
        self.stderr_error = False
        self.io_error = False
        self.threads = []
        self._check()
        try:
            # A seekable regular-file descriptor is FFmpeg's only input. With
            # -protocol_whitelist fd it cannot follow file/network references.
            # The child owns a duplicate of fd 0; the parent closes its handle.
            if input_path is None:
                self.proc = subprocess.Popen(argv, stdin=subprocess.PIPE if encoder else subprocess.DEVNULL,
                                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0, shell=False)
            else:
                with input_path.open('rb') as source:
                    self.proc = subprocess.Popen(argv, stdin=source, stdout=subprocess.PIPE,
                                                 stderr=subprocess.PIPE, bufsize=0, shell=False)
        except FileNotFoundError:
            message = "CUDA video worker must be built and installed" if encoder else "FFmpeg and ffprobe must be installed"
            raise VideoError("video_dependency_missing", message) from None
        except OSError:
            raise VideoError("video_encode_failed" if encoder else "video_decode_failed", "could not start the video worker") from None
        try:
            for fn in (self._read_stdout, self._read_stderr, self._watch):
                t = threading.Thread(target=fn, name="strata-video-io", daemon=True)
                t.start()
                self.threads.append(t)
        except BaseException:
            self.close()
            raise

    def _check(self):
        self.cancel.check()
        if time.monotonic() >= self.deadline:
            raise VideoError("video_timeout", "video worker deadline exceeded")

    def _put(self, q, item):
        while not self.stop.is_set():
            try:
                q.put(item, timeout=0.05)
                return
            except queue.Full:
                pass

    def _read_stdout(self):
        try:
            while not self.stop.is_set():
                data = self.proc.stdout.read(65536)
                if not data:
                    break
                self._put(self.stdout, data)
        except OSError:
            self.io_error = True
        finally:
            self._put(self.stdout, _EOF)

    def _read_stderr(self):
        try:
            # Use buffered readline; one bounded line at a time. Do not let FFmpeg
            # diagnostics or embedded metadata accumulate in Python memory.
            import io
            with io.BufferedReader(self.proc.stderr, buffer_size=8192) as pipe:
                while not self.stop.is_set():
                    line = pipe.readline(65536)
                    if not line:
                        break
                    if not self.showinfo:
                        if not self.encoder:
                            self.stderr_error = True  # ffprobe runs at -v error
                        # CUDA may emit benign library diagnostics; trust exit
                        # status and binary framing, never leak local paths.
                        continue
                    match = _SHOW.match(line)
                    if match is None:
                        continue
                    value = match.group(1)
                    base = _BASE.match(value)
                    frame = _FRAME.search(value)
                    if base:
                        self._put(self.events, ("base", tuple(map(int, base.groups()))))
                    elif frame:
                        self._put(self.events, ("frame", tuple(map(int, frame.groups()))))
                    elif re.match(rb"n:\s*\d+\s+pts:", value):
                        self._put(self.events, ("invalid", ()))
        except (OSError, ValueError):
            self.io_error = True
        finally:
            self._put(self.events, _EOF)

    def _kill(self):
        if self.proc.poll() is None:
            try:
                self.proc.kill()
            except OSError:
                pass

    def _watch(self):
        while not self.stop.wait(0.05):
            if self.proc.poll() is not None:
                return
            if self.cancel.is_set() or time.monotonic() >= self.deadline:
                self._kill()
                return

    def _get(self, q):
        while True:
            self._check()
            try:
                item = q.get(timeout=0.05)
                # Cancellation may kill a child while get() waits for EOF.
                # Do not misclassify that EOF as corrupt media/short output.
                self._check()
                return item
            except queue.Empty:
                pass

    def _more(self):
        if self.out_eof:
            return False
        data = self._get(self.stdout)
        if data is _EOF:
            self.out_eof = True
            return False
        self.buffer.extend(data)
        return True

    def read_exact(self, size):
        self._check()
        while len(self.buffer) < size and self._more():
            pass
        self._check()
        if len(self.buffer) < size:
            if self.encoder:
                raise VideoError("video_encode_failed", "CUDA worker returned incomplete output")
            raise VideoError("video_seek_mismatch", "decoder returned an incomplete frame sequence")
        result = bytes(memoryview(self.buffer)[:size])
        del self.buffer[:size]
        return result

    def write_exact(self, data: bytes):
        """Encoder only. Alternating one pair in / one slice out avoids deadlock.

        Watchdog kills the child on cancellation or deadline even when this
        thread is blocked in a pipe write. No writer-side unbounded queue.
        """
        if not self.encoder or self.proc.stdin is None or self.proc.stdin.closed:
            raise VideoError("video_encode_failed", "encoder input is not open")
        view = memoryview(data)
        while view:
            self._check()
            try:
                n = self.proc.stdin.write(view)
            except OSError:
                self._check()
                raise VideoError("video_encode_failed", "CUDA worker input failed") from None
            if not n:
                self._check()
                raise VideoError("video_encode_failed", "CUDA worker stopped accepting frames")
            view = view[n:]
        self._check()

    def close_input(self):
        self._check()
        if not self.encoder or self.proc.stdin is None:
            raise VideoError("video_encode_failed", "encoder input is not open")
        if not self.proc.stdin.closed:
            try:
                self.proc.stdin.close()
            except OSError:
                self._check()
                raise VideoError("video_encode_failed", "CUDA worker input close failed") from None

    def read_all(self, max_bytes):
        while self._more():
            if len(self.buffer) > max_bytes:
                raise VideoError("video_limit", "video metadata output exceeds limit")
        result = bytes(self.buffer)
        self.buffer.clear()
        self.finish()
        return result

    def lines(self):
        while True:
            self._check()
            pos = self.buffer.find(b'\n')
            if pos >= 0:
                if pos > 65536:
                    raise VideoError("video_limit", "video index row exceeds limit")
                line = bytes(self.buffer[:pos])
                del self.buffer[:pos + 1]
                yield line.rstrip(b'\r')
            elif len(self.buffer) > 65536:
                raise VideoError("video_limit", "video index row exceeds limit")
            elif not self._more():
                if self.buffer:
                    yield bytes(self.buffer).rstrip(b'\r')
                    self.buffer.clear()
                break
        self.finish()

    def event(self):
        event = self._get(self.events)
        return None if event is _EOF else event

    def finish(self):
        self._check()
        if self.encoder and not self.proc.stdin.closed:
            raise VideoError("video_encode_failed", "encoder input must be closed before EOF validation")
        # stdout must have ended; one byte of surplus data is a contract error.
        if self.buffer or self._more():
            if self.encoder:
                raise VideoError("video_encode_failed", "CUDA worker returned unexpected extra data")
            raise VideoError("video_seek_mismatch", "decoder returned unexpected extra data")
        while self.proc.poll() is None:
            self._check()
            time.sleep(0.01)
        # For ffprobe only, ensure the stderr worker has consumed the error log.
        if not self.showinfo:
            if self.event() is not None:
                raise VideoError("video_encode_failed" if self.encoder else "video_decode_failed", "invalid worker event")
        self._check()
        if self.proc.returncode or self.stderr_error or self.io_error:
            if self.encoder:
                raise VideoError("video_encode_failed", "CUDA worker failed")
            raise VideoError("video_decode_failed", "video worker failed or reported damaged media")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        self.stop.set()
        self._kill()
        try:
            self.proc.wait(timeout=2)
        except subprocess.TimeoutExpired:
            self._kill()
            self.proc.wait(timeout=2)
        for thread in self.threads:
            thread.join(timeout=2)
        for pipe in (self.proc.stdin, self.proc.stdout, self.proc.stderr):
            if pipe is not None and not pipe.closed:
                pipe.close()
