import ctypes
import queue
import threading
from collections.abc import Iterable, Iterator
from contextlib import suppress

import torch


class PrefetchIterator:
    """Iterable wrapper that prefetches items ahead on a single background thread.

    Wrapping an iterable in PrefetchIterator lets the producer-side work (disk reads, unpickling, pinning) overlap with
    whatever the consumer is doing between iterations.

    The producer uses the same CUDA stream as the consumer, the default stream: copies to the GPU are queued in order
    with the training work, so the consumer can use the tensors without any synchronization. Copies from pinned memory
    with non_blocking=True don't make the producer wait for the training work queued before them.
    """

    def __init__(self, iterable: Iterable, queue_size: int = 1, stop_poll_interval: float = 0.1):
        self._iterable = iterable
        self._queue_size = queue_size
        # How often the producer checks the stop signal while blocked on put.
        self._stop_poll_interval = stop_poll_interval

    def __iter__(self) -> Iterator:
        q: queue.Queue = queue.Queue(maxsize=self._queue_size)
        stop_event = threading.Event()
        # the current device is thread-local. Multi-GPU sets it in the training thread only, and "cuda" without an
        # index means the current device
        device = torch.cuda.current_device() if torch.cuda.is_available() else None

        def put_or_stop(value) -> bool:
            # Block on put, but periodically wake to check the stop signal so
            # we can exit if the consumer has gone away.
            while not stop_event.is_set():
                with suppress(queue.Full):
                    q.put(value, timeout=self._stop_poll_interval)
                    return True
            return False

        def producer():
            # The producer's CPU work comes in many small pieces, such as pin_memory() copying each loaded tensor. Above
            # 32768 elements torch runs such a copy on its OpenMP threads, which keep spinning for ~14 ms after each
            # one: with a copy every few ms, 5 threads stay at 100% CPU. Single-threaded, each copy takes some 10 us.
            # OpenMP's thread count is a per-thread setting, unlike torch.set_num_threads, which changes it for the
            # process.
            # without OpenMP in torch, or where the symbol is not found this way, the default stays
            with suppress(OSError, AttributeError):
                ctypes.CDLL(torch._C.__file__).omp_set_num_threads(1)
            if device is not None:
                torch.cuda.set_device(device)
            try:
                for item in self._iterable:
                    if not put_or_stop(item):
                        return
            except BaseException as e:
                put_or_stop(e)
                return
            put_or_stop(StopIteration())

        t = threading.Thread(target=producer, daemon=True)
        t.start()

        try:
            while True:
                item = q.get()
                if isinstance(item, StopIteration):
                    return
                if isinstance(item, BaseException):
                    raise item
                yield item
        finally:
            # Signal the producer to stop and drain anything pending so it
            # can wake from a blocked put and observe the stop signal.
            stop_event.set()
            with suppress(queue.Empty):
                while True:
                    q.get_nowait()
            t.join()
