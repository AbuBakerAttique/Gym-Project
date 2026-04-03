"""Non-blocking TTS with cooldown (Day 5). pyttsx3 runs in a worker thread."""

from __future__ import annotations

import queue
import sys
import threading
import time
from typing import Optional

# Spoken phrases (work-plan style) keyed by on-screen form warning text
FORM_WARNING_VOICE = {
    "Keep elbows in!": "Keep your elbows in.",
    "Straighten your back!": "Straighten your back.",
    "Keep knees over feet!": "Keep your knees over your feet.",
    "Go deeper!": "Go deeper on the squat.",
    "Keep body in a straight line!": "Keep your body in a straight line.",
}


class VoiceAnnouncer:
    """Queue speech on a background thread; enforce minimum seconds between utterances."""

    def __init__(self, cooldown_sec: float = 4.0) -> None:
        self._cooldown = cooldown_sec
        self._last_utterance = 0.0
        self._lock = threading.Lock()
        self._q: queue.Queue[Optional[str]] = queue.Queue()
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    def _worker(self) -> None:
        engine = None
        try:
            import pyttsx3

            engine = pyttsx3.init()
        except Exception as exc:
            print(
                f"[voice] Text-to-speech disabled (pyttsx3 init failed): {exc}",
                file=sys.stderr,
                flush=True,
            )
        while True:
            text = self._q.get()
            if text is None:
                break
            if not engine:
                continue
            try:
                engine.say(text)
                engine.runAndWait()
            except Exception:
                pass

    def speak(self, phrase: str) -> None:
        """Speak if cooldown allows; coalesces spam from the main loop."""
        now = time.monotonic()
        with self._lock:
            if now - self._last_utterance < self._cooldown:
                return
            self._last_utterance = now
        self._q.put(phrase)

    def speak_form_warning(self, warning: str) -> None:
        line = FORM_WARNING_VOICE.get(warning, warning.rstrip("!") + ".")
        self.speak(line)

    def close(self) -> None:
        self._q.put(None)
        self._thread.join(timeout=2.0)
