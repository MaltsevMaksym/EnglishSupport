"""Desktop listener: say Translate, then an English phrase, see Russian."""

from __future__ import annotations

import argparse
import json
import logging
import queue
import sys
import threading
import time
import warnings
import zipfile
from pathlib import Path

warnings.filterwarnings("ignore", category=DeprecationWarning, message=".*audioop.*")

import audioop

import requests
import sounddevice as sd
import tkinter as tk
import vosk
from tkinter import messagebox

APP_DIR = Path(__file__).resolve().parent
MODEL_DIR = APP_DIR / "models" / "vosk-model-small-en-us-0.15"
MODEL_URL = "https://alphacephei.com/vosk/models/vosk-model-small-en-us-0.15.zip"
LOG_PATH = APP_DIR / "translate.log"
LOCK_PATH = APP_DIR / "translate_app.lock"
SAMPLE_RATE = 16000

TITLE = "Перевод EN → RU"
INSTRUCTION = "Скажите Translate, затем английскую фразу, и сделайте короткую паузу."
HINT_ONLY = "Слышно только Translate. Скажите после него английскую фразу и сделайте короткую паузу."
STATUS_LOADING = "Загрузка распознавания речи…"
STATUS_LISTEN = "Слушаю микрофон."
STATUS_HEARING = "Слышу речь…"
STATUS_KEYWORD = "Слышу Translate… говорите фразу и сделайте паузу."
STATUS_TRANSLATING = "Перевожу…"
STATUS_DONE = "Готово. Можно сказать Translate ещё раз."
STATUS_NET = "Фраза есть, перевод не получен. Для перевода нужен интернет."
STATUS_NO_MIC = "Микрофон не найден. Включите устройство ввода в параметрах звука Windows и запустите снова."

BG = "#16181d"
CARD = "#22262e"
TEXT = "#f4f6fb"
MUTED = "#a8b0bd"
ACCENT = "#8eb6ff"
GOLD = "#ffe08a"
AMBER = "#f0c674"
GREEN = "#7dcea0"
RED = "#f0a0a0"


def setup_logging() -> None:
    logging.basicConfig(
        filename=LOG_PATH,
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        encoding="utf-8",
    )


def extract_after_keyword(text: str) -> str | None:
    """Return the phrase after the word Translate.

    None means the keyword was not said. An empty string means the keyword
    was said with nothing after it.
    """
    words = text.split()
    for index, word in enumerate(words):
        if word.strip(".,!?;:\"'()[]{}").lower() == "translate":
            return " ".join(words[index + 1 :]).strip()
    return None


def _clean_translation(value: str) -> str:
    value = " ".join(value.replace("\n", " ").split())
    if not value or "MYMEMORY WARNING" in value.upper():
        return ""
    return value


def translate_en_to_ru(text: str) -> str:
    """Translate English text to Russian. Needs the network. No API key."""
    phrase = " ".join(text.split())
    if not phrase:
        raise ValueError("empty phrase")
    phrase = phrase[:400]
    errors: list[str] = []
    try:
        response = requests.get(
            "https://api.mymemory.translated.net/get",
            params={"q": phrase, "langpair": "en|ru"},
            timeout=12,
        )
        response.raise_for_status()
        payload = response.json()
        translated = _clean_translation(payload.get("responseData", {}).get("translatedText", ""))
        if translated:
            return translated
        errors.append("MyMemory returned no translation")
    except (requests.RequestException, ValueError, TypeError) as exc:
        errors.append(f"MyMemory: {exc}")
        logging.warning("MyMemory failed: %s", exc)

    try:
        response = requests.get(
            "https://translate.googleapis.com/translate_a/single",
            params={"client": "gtx", "sl": "en", "tl": "ru", "dt": "t", "q": phrase},
            timeout=12,
        )
        response.raise_for_status()
        payload = response.json()
        parts = payload[0] if isinstance(payload, list) and payload else []
        translated = _clean_translation("".join(part[0] for part in parts if part and part[0]))
        if translated:
            return translated
        errors.append("Google returned no translation")
    except (requests.RequestException, ValueError, TypeError, IndexError) as exc:
        errors.append(f"Google: {exc}")
        logging.warning("Google translate failed: %s", exc)

    raise RuntimeError("; ".join(errors) or "translation failed")


def model_ready(path: Path = MODEL_DIR) -> bool:
    return (path / "conf").is_dir() and (path / "am").is_dir()


def ensure_model(on_status) -> Path:
    if model_ready():
        return MODEL_DIR
    MODEL_DIR.parent.mkdir(parents=True, exist_ok=True)
    archive = MODEL_DIR.parent / "vosk-model-small-en-us-0.15.zip"
    on_status("Скачиваю модель речи (один раз, около 40 МБ)…")
    try:
        with requests.get(MODEL_URL, stream=True, timeout=30) as response:
            response.raise_for_status()
            with archive.open("wb") as handle:
                for chunk in response.iter_content(chunk_size=1024 * 256):
                    if chunk:
                        handle.write(chunk)
        on_status("Распаковываю модель речи…")
        with zipfile.ZipFile(archive) as bundle:
            bundle.extractall(MODEL_DIR.parent)
    except Exception:
        archive.unlink(missing_ok=True)
        raise
    finally:
        archive.unlink(missing_ok=True)
    if not model_ready():
        raise RuntimeError(f"model files missing in {MODEL_DIR}")
    return MODEL_DIR


def ranked_input_devices() -> list[tuple[int, int, dict]]:
    ranked: list[tuple[int, int, dict]] = []
    for index, info in enumerate(sd.query_devices()):
        if int(info["max_input_channels"]) < 1:
            continue
        name = str(info["name"]).lower()
        if any(token in name for token in ("stereo mix", "miks stereo", "mapper", "what u hear")):
            score = 0
        elif any(token in name for token in ("microphone", "mikrofon", "mic input", "микрофон")):
            score = 3
        elif "line" in name or "wejście" in name or "wejscie" in name:
            score = 1
        else:
            score = 2
        ranked.append((score, index, info))
    ranked.sort(key=lambda item: (-item[0], item[1]))
    return ranked


def downmix(pcm: bytes, channels: int) -> bytes:
    if channels == 2:
        pcm = pcm[: len(pcm) - (len(pcm) % 4)]
        if not pcm:
            return b""
        return audioop.tomono(pcm, 2, 0.5, 0.5)
    return pcm[: len(pcm) - (len(pcm) % 2)]


def tail(text: str, limit: int = 140) -> str:
    text = " ".join(text.split())
    if len(text) <= limit:
        return text
    return "…" + text[-(limit - 1) :]


def acquire_single_instance():
    handle = LOCK_PATH.open("a+")
    handle.write(" ")
    handle.flush()
    handle.seek(0)
    try:
        import msvcrt

        msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
    except OSError:
        handle.close()
        return None
    return handle


class TranslatorApp:
    def __init__(self) -> None:
        self.root = tk.Tk()
        self.root.title(TITLE)
        self.root.geometry("860x640")
        self.root.minsize(680, 520)
        self.root.configure(bg=BG)
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.stop = threading.Event()
        self.events: queue.Queue = queue.Queue()
        self.jobs = 0
        self.jobs_lock = threading.Lock()
        self._status = ""
        self._build()
        self.thread = threading.Thread(target=self._worker, name="listener", daemon=True)
        self.thread.start()
        self.root.after(100, self._poll)

    def _build(self) -> None:
        self.root.grid_columnconfigure(0, weight=1)
        self.root.grid_rowconfigure(3, weight=1)
        self.root.grid_rowconfigure(5, weight=2)

        header = tk.Frame(self.root, bg=BG)
        header.grid(row=0, column=0, sticky="ew", padx=24, pady=(20, 4))
        tk.Label(header, text=TITLE, bg=BG, fg=TEXT, font=("Segoe UI", 22, "bold")).pack(side="left")
        self.dot = tk.Label(header, text="●", bg=BG, fg=AMBER, font=("Segoe UI", 16))
        self.dot.pack(side="right")

        self.status = tk.Label(
            self.root, text=STATUS_LOADING, bg=BG, fg=MUTED, font=("Segoe UI", 12), anchor="w"
        )
        self.status.grid(row=1, column=0, sticky="ew", padx=24)

        self.banner = tk.Label(
            self.root,
            text=INSTRUCTION,
            bg=BG,
            fg=ACCENT,
            font=("Segoe UI", 12),
            anchor="w",
            justify="left",
            wraplength=800,
        )
        self.banner.grid(row=2, column=0, sticky="ew", padx=24, pady=(6, 12))

        self.source = self._card("Английский", 3, TEXT)
        self.translation = self._card("Русский", 5, GOLD, size=22)

        footer = tk.Frame(self.root, bg=BG)
        footer.grid(row=6, column=0, sticky="ew", padx=24, pady=(8, 16))
        self.topmost = tk.BooleanVar(value=True)
        self.root.attributes("-topmost", True)
        tk.Checkbutton(
            footer,
            text="Поверх других окон",
            variable=self.topmost,
            command=self._toggle_topmost,
            bg=BG,
            fg=MUTED,
            selectcolor=CARD,
            activebackground=BG,
            activeforeground=TEXT,
            font=("Segoe UI", 10),
        ).pack(side="left")
        self.mic_label = tk.Label(footer, text="", bg=BG, fg=MUTED, font=("Segoe UI", 10))
        self.mic_label.pack(side="right")

    def _card(self, caption: str, row: int, color: str, size: int = 16) -> tk.Text:
        frame = tk.Frame(self.root, bg=BG)
        frame.grid(row=row, column=0, sticky="nsew", padx=24, pady=(0, 8))
        frame.grid_columnconfigure(0, weight=1)
        frame.grid_rowconfigure(1, weight=1)
        tk.Label(frame, text=caption, bg=BG, fg=MUTED, font=("Segoe UI", 10, "bold")).grid(
            row=0, column=0, sticky="w", pady=(0, 4)
        )
        widget = tk.Text(
            frame,
            height=4 if size < 20 else 5,
            bg=CARD,
            fg=color,
            insertbackground=color,
            relief="flat",
            wrap="word",
            font=("Segoe UI", size),
            padx=12,
            pady=10,
            highlightthickness=0,
        )
        widget.grid(row=1, column=0, sticky="nsew")
        widget.bind("<Key>", self._readonly_key)
        return widget

    @staticmethod
    def _readonly_key(event) -> str | None:
        if (event.state & 0x4) and event.keysym.lower() in {"c", "a", "insert"}:
            return None
        return "break"

    def _toggle_topmost(self) -> None:
        self.root.attributes("-topmost", bool(self.topmost.get()))

    def _set_text(self, widget: tk.Text, value: str) -> None:
        widget.delete("1.0", "end")
        widget.insert("1.0", value)

    def _set_status(self, text: str, color: str) -> None:
        if text == self._status and self.dot.cget("fg") == color:
            return
        self._status = text
        self.status.configure(text=text, fg=MUTED if color != RED else RED)
        self.dot.configure(fg=color)

    def _poll(self) -> None:
        while True:
            try:
                kind, payload = self.events.get_nowait()
            except queue.Empty:
                break
            if kind == "status":
                text, color = payload
                self._set_status(text, color)
            elif kind == "banner":
                text, color = payload
                self.banner.configure(text=text, fg=color)
            elif kind == "partial":
                self.mic_label.configure(text=payload)
            elif kind == "source":
                self._set_text(self.source, payload)
            elif kind == "translation":
                self._set_text(self.translation, payload)
            elif kind == "mic":
                self.mic_label.configure(text=payload)
        if not self.stop.is_set():
            self.root.after(100, self._poll)

    def _emit(self, kind: str, payload) -> None:
        self.events.put((kind, payload))

    def _worker(self) -> None:
        stream = None
        try:
            self._emit("status", (STATUS_LOADING, AMBER))
            model_path = ensure_model(lambda text: self._emit("status", (text, AMBER)))
            vosk.SetLogLevel(-1)
            model = vosk.Model(str(model_path))
            candidates = ranked_input_devices()
            if not candidates:
                self._emit("status", (STATUS_NO_MIC, RED))
                self._emit("banner", (STATUS_NO_MIC, AMBER))
                logging.error("no input device")
                return
            audio_q: queue.Queue[bytes] = queue.Queue(maxsize=48)
            last_error: Exception | None = None
            chosen = None
            channels = 1
            rate = SAMPLE_RATE
            for _score, index, info in candidates:
                channels = 1 if int(info["max_input_channels"]) < 2 else 2
                rate = int(info["default_samplerate"] or SAMPLE_RATE)
                stream = None
                try:
                    stream = sd.RawInputStream(
                        samplerate=rate,
                        blocksize=0,
                        device=index,
                        dtype="int16",
                        channels=channels,
                        callback=lambda indata, frames, time_info, status, q=audio_q: self._on_audio(
                            q, indata, status
                        ),
                    )
                    stream.start()
                    chosen = info
                    break
                except Exception as exc:
                    last_error = exc
                    logging.warning("could not open device %s: %s", info["name"], exc)
                    if stream is not None:
                        try:
                            stream.close()
                        except Exception:
                            logging.debug("closing failed device", exc_info=True)
                    stream = None
            if stream is None or chosen is None:
                message = f"Не удалось открыть микрофон. {last_error}"
                self._emit("status", (message, RED))
                self._emit("banner", (message, AMBER))
                logging.error("microphone open failed: %s", last_error)
                return
            mic_name = str(chosen["name"])
            logging.info("listening device=%s rate=%s channels=%s", mic_name, rate, channels)
            self._emit("mic", mic_name)
            self._emit("status", (STATUS_LISTEN, GREEN))
            self._emit("banner", (INSTRUCTION, ACCENT))
            recognizer = vosk.KaldiRecognizer(model, SAMPLE_RATE)
            rate_state = None
            utterance_at = time.monotonic()
            partial = ""
            while not self.stop.is_set():
                try:
                    raw = audio_q.get(timeout=0.2)
                except queue.Empty:
                    continue
                mono = downmix(raw, channels)
                if not mono:
                    continue
                try:
                    pcm, rate_state = audioop.ratecv(mono, 2, 1, rate, SAMPLE_RATE, rate_state)
                except audioop.error as exc:
                    logging.warning("resample failed: %s", exc)
                    rate_state = None
                    continue
                if not pcm:
                    continue
                if recognizer.AcceptWaveform(pcm):
                    text = json.loads(recognizer.Result()).get("text", "").strip()
                    partial = ""
                    utterance_at = time.monotonic()
                    self._emit("partial", mic_name)
                    self._handle_text(text)
                else:
                    partial = json.loads(recognizer.PartialResult()).get("partial", "").strip()
                    if partial:
                        self._emit("partial", tail(partial))
                    if keyword_in(partial):
                        self._emit("status", (STATUS_KEYWORD, AMBER))
                    elif partial:
                        self._emit("status", (STATUS_HEARING, GREEN))
                    if time.monotonic() - utterance_at > 25 and not keyword_in(partial):
                        recognizer = vosk.KaldiRecognizer(model, SAMPLE_RATE)
                        utterance_at = time.monotonic()
                        partial = ""
                        self._emit("partial", mic_name)
                        self._emit("status", (STATUS_LISTEN, GREEN))
        except Exception as exc:
            logging.exception("listener failed")
            self._emit("status", (f"Ошибка прослушивания: {exc}", RED))
            self._emit("banner", ("Перезапустите приложение. Подробности в translate.log.", AMBER))
        finally:
            if stream is not None:
                try:
                    stream.stop()
                    stream.close()
                except Exception:
                    logging.exception("closing microphone")

    @staticmethod
    def _on_audio(audio_q: queue.Queue, indata, status) -> None:
        if status:
            logging.info("audio status: %s", status)
        payload = bytes(indata)
        try:
            audio_q.put_nowait(payload)
        except queue.Full:
            try:
                audio_q.get_nowait()
            except queue.Empty:
                return
            try:
                audio_q.put_nowait(payload)
            except queue.Full:
                return

    def _handle_text(self, text: str) -> None:
        if not text:
            self._emit("status", (STATUS_LISTEN, GREEN))
            return
        logging.info("heard: %s", text)
        phrase = extract_after_keyword(text)
        if phrase is None:
            self._emit("status", (STATUS_LISTEN, GREEN))
            return
        if not phrase:
            self._emit("banner", (HINT_ONLY, AMBER))
            self._emit("status", (HINT_ONLY, AMBER))
            logging.info("keyword only")
            return
        with self.jobs_lock:
            self.jobs += 1
            job = self.jobs
        self._emit("source", phrase)
        self._emit("translation", "")
        self._emit("banner", (INSTRUCTION, ACCENT))
        self._emit("status", (STATUS_TRANSLATING, AMBER))
        threading.Thread(
            target=self._translate_job, args=(job, phrase), name="translate", daemon=True
        ).start()

    def _translate_job(self, job: int, phrase: str) -> None:
        try:
            russian = translate_en_to_ru(phrase)
        except Exception as exc:
            logging.warning("translation failed for %r: %s", phrase, exc)
            with self.jobs_lock:
                if job != self.jobs:
                    return
            self._emit("status", (STATUS_NET, RED))
            self._emit("banner", (STATUS_NET, AMBER))
            return
        with self.jobs_lock:
            if job != self.jobs:
                return
        self._emit("translation", russian)
        self._emit("status", (STATUS_DONE, GREEN))
        self._emit("banner", (INSTRUCTION, ACCENT))
        logging.info("translated: %s -> %s", phrase, russian)

    def run(self) -> None:
        self.root.mainloop()

    def close(self) -> None:
        self.stop.set()
        self.thread.join(timeout=2)
        self.root.destroy()


def keyword_in(text: str) -> bool:
    return extract_after_keyword(text) is not None


def enable_dpi() -> None:
    try:
        import ctypes

        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        logging.debug("DPI awareness not set", exc_info=True)


def run_check() -> int:
    samples = {
        "translate": "",
        "Translate the door is open": "the door is open",
        "please translate the red door": "the red door",
        "the cat sat on the mat": None,
        "translated slowly": None,
        "translate,": "",
    }
    for source, expected in samples.items():
        got = extract_after_keyword(source)
        if got != expected:
            print(f"keyword mismatch for {source!r}: {got!r} != {expected!r}")
            return 1
    print("keyword checks ok")
    devices = ranked_input_devices()
    if not devices:
        print("no input device")
        return 1
    _score, index, info = devices[0]
    channels = 1 if int(info["max_input_channels"]) < 2 else 2
    rate = int(info["default_samplerate"] or SAMPLE_RATE)
    print(f"opening {info['name']!r} rate={rate} channels={channels}")
    chunks: list[bytes] = []

    def callback(indata, frames, time_info, status) -> None:
        chunks.append(bytes(indata))

    with sd.RawInputStream(
        samplerate=rate,
        blocksize=0,
        device=index,
        dtype="int16",
        channels=channels,
        callback=callback,
    ):
        time.sleep(0.4)
    raw = b"".join(chunks)
    mono = downmix(raw, channels)
    peak = 0
    if mono:
        import array

        samples_i = array.array("h")
        samples_i.frombytes(mono[: len(mono) - (len(mono) % 2)])
        peak = max((abs(item) for item in samples_i), default=0)
    print(f"captured bytes={len(raw)} peak={peak}")
    model_path = ensure_model(print)
    vosk.SetLogLevel(-1)
    model = vosk.Model(str(model_path))
    recognizer = vosk.KaldiRecognizer(model, SAMPLE_RATE)
    if mono:
        pcm, _state = audioop.ratecv(mono, 2, 1, rate, SAMPLE_RATE, None)
        recognizer.AcceptWaveform(pcm)
    print("recognizer", recognizer.FinalResult())
    russian = translate_en_to_ru("good morning")
    print("translation", russian)
    if not russian or russian.lower() == "good morning":
        print("translation looked empty")
        return 1
    print("check ok")
    return 0


def main(argv: list[str]) -> int:
    setup_logging()
    if "--check" in argv:
        try:
            return run_check()
        except Exception as exc:
            logging.exception("check failed")
            print(f"check failed: {exc}")
            return 1
    enable_dpi()
    lock = acquire_single_instance()
    if lock is None:
        root = tk.Tk()
        root.withdraw()
        messagebox.showinfo(TITLE, "Приложение уже запущено.")
        root.destroy()
        return 0
    logging.info("app started")
    app = TranslatorApp()
    try:
        app.run()
    finally:
        lock.close()
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Listen for Translate and show Russian.")
    parser.add_argument("--check", action="store_true", help="run startup checks and exit")
    args = parser.parse_args()
    sys.exit(main(["--check"] if args.check else []))
