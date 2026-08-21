from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from .config import app_data_dir


LANGUAGE_CODES = {
    "japan": ("ja", "JA"),
    "ch": ("zh-CN", "ZH"),
    "chinese_cht": ("zh-TW", "ZH"),
}

TARGET_LANGUAGE_CODES = {
    "en": ("en", "EN"),
    "th": ("th", "TH"),
}


class TranslationError(RuntimeError):
    pass


class TranslationCache:
    def __init__(self, path: Path | None = None) -> None:
        cache_path = path or app_data_dir() / "translations.sqlite3"
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        self._connection = sqlite3.connect(cache_path, check_same_thread=False)
        self._lock = threading.Lock()
        self._connection.execute(
            "CREATE TABLE IF NOT EXISTS translations "
            "(cache_key TEXT PRIMARY KEY, translated TEXT NOT NULL)"
        )

    def get(self, key: str) -> str | None:
        with self._lock:
            row = self._connection.execute(
                "SELECT translated FROM translations WHERE cache_key = ?", (key,)
            ).fetchone()
        return str(row[0]) if row else None

    def put(self, key: str, translated: str) -> None:
        with self._lock:
            self._connection.execute(
                "INSERT OR REPLACE INTO translations(cache_key, translated) VALUES (?, ?)",
                (key, translated),
            )
            self._connection.commit()

    def close(self) -> None:
        with self._lock:
            self._connection.close()


class Translator:
    def __init__(
        self,
        provider: str,
        source_language: str,
        deepl_api_key: str = "",
        target_language: str = "en",
        cache: TranslationCache | None = None,
    ) -> None:
        self.provider = provider
        self.source_language = source_language
        self.target_language = (
            target_language if target_language in TARGET_LANGUAGE_CODES else "en"
        )
        self.deepl_api_key = deepl_api_key.strip()
        self.cache = cache or TranslationCache()

    def translate(self, text: str) -> str:
        text = text.strip()
        if not text:
            return ""
        key = hashlib.sha256(
            f"{self.provider}\0{self.source_language}\0{self.target_language}\0{text}".encode(
                "utf-8"
            )
        ).hexdigest()
        cached = self.cache.get(key)
        if cached is not None:
            return cached

        if self.provider == "deepl":
            translated = self._translate_deepl(text)
        else:
            translated = self._translate_google(text)
        translated = translated.strip()
        self.cache.put(key, translated)
        return translated

    def _translate_google(self, text: str) -> str:
        source_code = LANGUAGE_CODES[self.source_language][0]
        target_code = TARGET_LANGUAGE_CODES[self.target_language][0]
        query = urllib.parse.urlencode(
            {
                "client": "gtx",
                "sl": source_code,
                "tl": target_code,
                "dt": "t",
                "q": text,
            }
        )
        request = urllib.request.Request(
            f"https://translate.googleapis.com/translate_a/single?{query}",
            headers={"User-Agent": "OnScreenTL/0.1"},
        )
        payload = _request_json(request)
        try:
            return "".join(segment[0] for segment in payload[0] if segment[0])
        except (IndexError, TypeError) as exc:
            raise TranslationError("Google returned an unexpected response.") from exc

    def _translate_deepl(self, text: str) -> str:
        if not self.deepl_api_key:
            raise TranslationError("Enter a DeepL API key in Settings.")
        source_code = LANGUAGE_CODES[self.source_language][1]
        target_code = TARGET_LANGUAGE_CODES[self.target_language][1]
        body = urllib.parse.urlencode(
            {"text": text, "source_lang": source_code, "target_lang": target_code}
        ).encode("utf-8")
        request = urllib.request.Request(
            "https://api-free.deepl.com/v2/translate",
            data=body,
            headers={
                "Authorization": f"DeepL-Auth-Key {self.deepl_api_key}",
                "Content-Type": "application/x-www-form-urlencoded",
                "User-Agent": "OnScreenTL/0.1",
            },
        )
        payload = _request_json(request)
        try:
            return str(payload["translations"][0]["text"])
        except (KeyError, IndexError, TypeError) as exc:
            raise TranslationError("DeepL returned an unexpected response.") from exc

    def close(self) -> None:
        self.cache.close()


def _request_json(request: urllib.request.Request) -> object:
    try:
        with urllib.request.urlopen(request, timeout=12) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:200]
        raise TranslationError(f"Translation service error ({exc.code}): {detail}") from exc
    except (urllib.error.URLError, TimeoutError) as exc:
        raise TranslationError(f"Could not reach the translation service: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise TranslationError("Translation service returned invalid data.") from exc
