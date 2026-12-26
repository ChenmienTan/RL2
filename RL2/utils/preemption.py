import signal
import threading
from typing import Optional, Sequence


class PreemptionHandler:
    """Record preemption signals so trainers can checkpoint and exit safely."""

    def __init__(self, signals: Optional[Sequence[int]] = None):

        if signals is None:
            signals = [signal.SIGTERM]
            if hasattr(signal, "SIGUSR1"):
                signals.append(signal.SIGUSR1)

        self._signals = tuple(signals)
        self._requested = False
        self._received_signal: Optional[int] = None
        self._previous_handlers = {}
        self._installed = False

    @property
    def requested(self) -> bool:
        return self._requested

    @property
    def received_signal(self) -> Optional[int]:
        return self._received_signal

    def request(self):
        self._requested = True

    def reset(self):
        self._requested = False
        self._received_signal = None

    def _handle(self, signum: int, frame):
        self._requested = True
        self._received_signal = signum

    def install(self):
        if self._installed:
            return
        if threading.current_thread() is not threading.main_thread():
            return
        for signum in self._signals:
            try:
                self._previous_handlers[signum] = signal.getsignal(signum)
                signal.signal(signum, self._handle)
            except (ValueError, OSError):
                continue
        self._installed = True

    def restore(self):
        if not self._installed:
            return
        for signum, previous_handler in self._previous_handlers.items():
            try:
                signal.signal(signum, previous_handler)
            except (ValueError, OSError):
                continue
        self._previous_handlers.clear()
        self._installed = False


_PREEMPTION_HANDLER: Optional[PreemptionHandler] = None


def get_preemption_handler() -> PreemptionHandler:
    global _PREEMPTION_HANDLER
    if _PREEMPTION_HANDLER is None:
        _PREEMPTION_HANDLER = PreemptionHandler()
    return _PREEMPTION_HANDLER