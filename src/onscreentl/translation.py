from __future__ import annotations

import hashlib
import json
import logging
import re
import sqlite3
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator, Sequence

from .config import app_data_dir
from .glossaries import ACTIVE_GLOSSARY_PROFILES, builtin_glossary


@dataclass(frozen=True, slots=True)
class _PreparedText:
    """One text with its glossary substitutions and cache key resolved."""

    text: str
    prepared: str
    replacements: dict[str, str]
    target_terms: tuple[str, ...]
    key: str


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


class _RateLimitError(TranslationError):
    def __init__(self, retry_after: float) -> None:
        super().__init__("Translation service rate limit reached (429).")
        self.retry_after = retry_after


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
        self._connection.execute(
            "CREATE TABLE IF NOT EXISTS corrections ("
            "provider TEXT NOT NULL, source_language TEXT NOT NULL, "
            "target_language TEXT NOT NULL, source_text TEXT NOT NULL, "
            "translated TEXT NOT NULL, "
            "PRIMARY KEY(provider, source_language, target_language, source_text))"
        )
        self._connection.execute(
            "CREATE TABLE IF NOT EXISTS glossary ("
            "source_language TEXT NOT NULL, target_language TEXT NOT NULL, "
            "source_term TEXT NOT NULL, target_term TEXT NOT NULL, "
            "PRIMARY KEY(source_language, target_language, source_term))"
        )
        self._connection.execute(
            "CREATE TABLE IF NOT EXISTS profiled_corrections ("
            "profile TEXT NOT NULL, provider TEXT NOT NULL, "
            "source_language TEXT NOT NULL, target_language TEXT NOT NULL, "
            "source_text TEXT NOT NULL, translated TEXT NOT NULL, "
            "PRIMARY KEY(profile, provider, source_language, target_language, source_text))"
        )
        self._connection.execute(
            "CREATE TABLE IF NOT EXISTS profiled_glossary ("
            "profile TEXT NOT NULL, source_language TEXT NOT NULL, "
            "target_language TEXT NOT NULL, source_term TEXT NOT NULL, "
            "target_term TEXT NOT NULL, "
            "PRIMARY KEY(profile, source_language, target_language, source_term))"
        )
        self._connection.execute(
            "INSERT OR IGNORE INTO profiled_corrections "
            "SELECT 'general', provider, source_language, target_language, "
            "source_text, translated FROM corrections"
        )
        self._connection.execute(
            "INSERT OR IGNORE INTO profiled_glossary "
            "SELECT 'general', source_language, target_language, source_term, "
            "target_term FROM glossary"
        )
        self._connection.commit()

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

    def get_correction(
        self,
        provider: str,
        source_language: str,
        target_language: str,
        source_text: str,
        profile: str = "general",
    ) -> str | None:
        profile = _active_profile(profile)
        profiles = [profile] if profile == "general" else [profile, "general"]
        with self._lock:
            for candidate in profiles:
                row = self._connection.execute(
                    "SELECT translated FROM profiled_corrections WHERE profile = ? "
                    "AND provider = ? AND source_language = ? "
                    "AND target_language = ? AND source_text = ?",
                    (
                        candidate,
                        provider,
                        source_language,
                        target_language,
                        source_text,
                    ),
                ).fetchone()
                if row:
                    return str(row[0])
        return None

    def put_correction(
        self,
        provider: str,
        source_language: str,
        target_language: str,
        source_text: str,
        translated: str,
        profile: str = "general",
    ) -> None:
        with self._lock:
            self._connection.execute(
                "INSERT OR REPLACE INTO profiled_corrections("
                "profile, provider, source_language, target_language, "
                "source_text, translated) VALUES (?, ?, ?, ?, ?, ?)",
                (
                    _active_profile(profile),
                    provider,
                    source_language,
                    target_language,
                    source_text.strip(),
                    translated.strip(),
                ),
            )
            self._connection.commit()

    def glossary_entries(
        self,
        source_language: str,
        target_language: str,
        profile: str = "general",
    ) -> list[tuple[str, str]]:
        profile = _active_profile(profile)
        merged = dict(builtin_glossary(profile, target_language))
        profiles = ["general"] if profile == "general" else ["general", profile]
        with self._lock:
            for candidate in profiles:
                rows = self._connection.execute(
                    "SELECT source_term, target_term FROM profiled_glossary "
                    "WHERE profile = ? AND source_language = ? "
                    "AND target_language = ?",
                    (candidate, source_language, target_language),
                ).fetchall()
                merged.update((str(source), str(target)) for source, target in rows)
        return sorted(merged.items(), key=lambda item: (-len(item[0]), item[0]))

    def put_glossary(
        self,
        source_language: str,
        target_language: str,
        source_term: str,
        target_term: str,
        profile: str = "general",
    ) -> None:
        with self._lock:
            self._connection.execute(
                "INSERT OR REPLACE INTO profiled_glossary("
                "profile, source_language, target_language, source_term, target_term"
                ") VALUES (?, ?, ?, ?, ?)",
                (
                    _active_profile(profile),
                    source_language,
                    target_language,
                    source_term.strip(),
                    target_term.strip(),
                ),
            )
            self._connection.commit()

    def close(self) -> None:
        with self._lock:
            self._connection.close()


class Translator:
    # DeepL accepts up to 50 text parameters in one request.
    DEEPL_BATCH_SIZE = 50
    GOOGLE_REQUEST_INTERVAL_SECONDS = 0.5
    GOOGLE_RATE_LIMIT_BACKOFF_SECONDS = 60.0

    def __init__(
        self,
        provider: str,
        source_language: str,
        deepl_api_key: str = "",
        target_language: str = "en",
        cache: TranslationCache | None = None,
        glossary_profile: str = "general",
    ) -> None:
        self.provider = provider
        self.source_language = source_language
        self.target_language = (
            target_language if target_language in TARGET_LANGUAGE_CODES else "en"
        )
        self.deepl_api_key = deepl_api_key.strip()
        self.glossary_profile = _active_profile(glossary_profile)
        self.cache = cache or TranslationCache()
        self._google_request_lock = threading.Lock()
        self._deepl_request_slots = threading.BoundedSemaphore(2)
        self._cache_key_locks_guard = threading.Lock()
        self._cache_key_locks: dict[str, tuple[threading.Lock, int]] = {}
        self._next_google_request_at = 0.0
        self._google_blocked_until = 0.0

    def set_glossary_profile(self, profile: str) -> None:
        self.glossary_profile = _active_profile(profile)

    @contextmanager
    def _cache_miss_lock(self, key: str) -> Iterator[None]:
        """Deduplicate one cache key without serializing unrelated DeepL text."""

        with self._cache_key_locks_guard:
            entry = self._cache_key_locks.get(key)
            if entry is None:
                lock = threading.Lock()
                users = 1
            else:
                lock, users = entry
                users += 1
            self._cache_key_locks[key] = (lock, users)

        lock.acquire()
        try:
            yield
        finally:
            lock.release()
            with self._cache_key_locks_guard:
                current_lock, users = self._cache_key_locks[key]
                if users <= 1:
                    del self._cache_key_locks[key]
                else:
                    self._cache_key_locks[key] = (current_lock, users - 1)

    def correction_for(self, text: str) -> str | None:
        text = text.strip()
        if not text:
            return None
        return self.cache.get_correction(
            self.provider,
            self.source_language,
            self.target_language,
            text,
            self.glossary_profile,
        )

    def translate(self, text: str) -> str:
        text = text.strip()
        if not text:
            return ""
        corrected = self.correction_for(text)
        if corrected is not None:
            return corrected
        item = self._prepare(text)
        cached = self._cached(item)
        if cached is not None:
            return cached

        # A key-specific lock still deduplicates identical text. Google remains
        # globally serialized, while DeepL can translate two distinct misses at
        # once so menu/UI work does not hold up changing dialogue.
        with self._cache_miss_lock(item.key):
            cached = self._cached(item)
            if cached is not None:
                return cached

            if self.provider == "deepl":
                with self._deepl_request_slots:
                    translated = self._translate_deepl(item.prepared)
            else:
                with self._google_request_lock:
                    translated = self._translate_google_with_backoff(item.prepared)
            return self._finish(translated, item)

    def translate_many(self, texts: Sequence[str]) -> list[str]:
        """Translate several texts, using one request where the provider allows.

        Corrections and cache hits resolve without touching the network. Only
        DeepL can carry several texts in a single request: the Google endpoint
        is unofficial and its multi-text response shape is unspecified, so a
        mis-ordered batch there would draw one line's translation over another
        line's box. That path stays sequential.
        """

        results = [""] * len(texts)
        pending: list[tuple[int, _PreparedText]] = []
        for index, raw in enumerate(texts):
            text = raw.strip()
            if not text:
                continue
            corrected = self.correction_for(text)
            if corrected is not None:
                results[index] = corrected
                continue
            item = self._prepare(text)
            cached = self._cached(item)
            if cached is not None:
                results[index] = cached
                continue
            pending.append((index, item))

        if not pending:
            return results

        unique: dict[str, _PreparedText] = {}
        for _, item in pending:
            unique.setdefault(item.key, item)

        if self.provider == "deepl" and len(unique) > 1:
            translated_by_key = self._translate_deepl_many(list(unique.values()))
        else:
            translated_by_key = {
                key: self.translate(item.text) for key, item in unique.items()
            }

        for index, item in pending:
            results[index] = translated_by_key.get(item.key, "")
        return results

    def _translate_deepl_many(self, items: list[_PreparedText]) -> dict[str, str]:
        """Send distinct cache misses to DeepL together, preserving order."""

        translated_by_key: dict[str, str] = {}
        # Take the key locks in a stable order so two batches sharing a text
        # cannot deadlock against each other.
        with ExitStack() as stack:
            outstanding: list[_PreparedText] = []
            for item in sorted(items, key=lambda entry: entry.key):
                stack.enter_context(self._cache_miss_lock(item.key))
                cached = self._cached(item)
                if cached is not None:
                    translated_by_key[item.key] = cached
                else:
                    outstanding.append(item)

            for start in range(0, len(outstanding), self.DEEPL_BATCH_SIZE):
                chunk = outstanding[start : start + self.DEEPL_BATCH_SIZE]
                with self._deepl_request_slots:
                    translations = self._translate_deepl_batch(
                        [item.prepared for item in chunk]
                    )
                for item, translated in zip(chunk, translations):
                    translated_by_key[item.key] = self._finish(translated, item)
        return translated_by_key

    def _prepare(self, text: str) -> _PreparedText:
        """Resolve glossary substitutions and the cache key for one text."""

        glossary = self.cache.glossary_entries(
            self.source_language,
            self.target_language,
            self.glossary_profile,
        )
        relevant_glossary = [
            entry for entry in glossary if entry[0] and entry[0] in text
        ]
        prepared_text, replacements = _apply_glossary_placeholders(
            text,
            relevant_glossary,
        )
        if relevant_glossary:
            glossary_key = json.dumps(
                relevant_glossary,
                ensure_ascii=False,
                separators=(",", ":"),
            )
            cache_material = (
                f"{self.provider}\0{self.source_language}\0{self.target_language}\0"
                f"{glossary_key}\0{text}"
            )
        else:
            # Preserve compatibility with every translation cached before
            # glossary support was added.
            cache_material = (
                f"{self.provider}\0{self.source_language}\0"
                f"{self.target_language}\0{text}"
            )
        return _PreparedText(
            text,
            prepared_text,
            replacements,
            tuple(replacements.values()),
            hashlib.sha256(cache_material.encode("utf-8")).hexdigest(),
        )

    def _cached(self, item: _PreparedText) -> str | None:
        cached = self.cache.get(item.key)
        if cached is None:
            return None
        return _normalize_translated_text(
            cached, self.target_language, item.target_terms
        )

    def _finish(self, translated: str, item: _PreparedText) -> str:
        translated = _restore_glossary_placeholders(translated, item.replacements)
        translated = _normalize_translated_text(
            translated, self.target_language, item.target_terms
        )
        self.cache.put(item.key, translated)
        return translated

    def _translate_google_with_backoff(self, text: str) -> str:
        now = time.monotonic()
        if now < self._google_blocked_until:
            remaining = max(1, int(self._google_blocked_until - now + 0.999))
            raise TranslationError(
                f"Google is rate-limited. Network requests are paused for "
                f"another {remaining} second(s); cached translations still work."
            )

        delay = self._next_google_request_at - now
        if delay > 0:
            time.sleep(delay)
        try:
            translated = self._translate_google(text)
        except _RateLimitError as exc:
            backoff = max(
                self.GOOGLE_RATE_LIMIT_BACKOFF_SECONDS,
                exc.retry_after,
            )
            self._google_blocked_until = time.monotonic() + backoff
            seconds = max(1, int(backoff + 0.999))
            raise TranslationError(
                f"Google rate limit reached (429). Network requests are paused "
                f"for {seconds} second(s); cached translations still work."
            ) from exc
        self._google_blocked_until = 0.0
        self._next_google_request_at = (
            time.monotonic() + self.GOOGLE_REQUEST_INTERVAL_SECONDS
        )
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

    def _translate_deepl_batch(self, texts: list[str]) -> list[str]:
        """Translate several texts in one DeepL request, preserving order."""

        if not self.deepl_api_key:
            raise TranslationError("Enter a DeepL API key in Settings.")
        source_code = LANGUAGE_CODES[self.source_language][1]
        target_code = TARGET_LANGUAGE_CODES[self.target_language][1]
        body = urllib.parse.urlencode(
            [("text", text) for text in texts]
            + [("source_lang", source_code), ("target_lang", target_code)]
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
        logging.info("deepl: one request carrying %d text(s)", len(texts))
        payload = _request_json(request)
        try:
            translated = [
                str(entry["text"]) for entry in payload["translations"]
            ]
        except (KeyError, IndexError, TypeError) as exc:
            raise TranslationError("DeepL returned an unexpected response.") from exc
        if len(translated) != len(texts):
            # Never guess at the pairing. A shifted batch would draw one
            # line's translation over a different line's box.
            raise TranslationError(
                f"DeepL returned {len(translated)} translations for "
                f"{len(texts)} texts."
            )
        return translated

    def close(self) -> None:
        self.cache.close()


def _active_profile(profile: str) -> str:
    return profile if profile in ACTIVE_GLOSSARY_PROFILES else "general"


def _apply_glossary_placeholders(
    text: str,
    glossary: list[tuple[str, str]],
) -> tuple[str, dict[str, str]]:
    prepared = text
    replacements: dict[str, str] = {}
    for index, (source_term, target_term) in enumerate(glossary):
        if not source_term or source_term not in prepared:
            continue
        token = f"ZXOSTL{index}XZ"
        prepared = prepared.replace(source_term, token)
        replacements[token] = target_term
    return prepared, replacements


def _restore_glossary_placeholders(
    translated: str,
    replacements: dict[str, str],
) -> str:
    for token, target_term in replacements.items():
        translated = translated.replace(token, target_term)
        translated = translated.replace(token.lower(), target_term)
    return translated


def _normalize_translated_text(
    translated: str,
    target_language: str,
    glossary_terms: Iterable[str] = (),
) -> str:
    """Clean provider artifacts without changing non-Thai translations."""

    translated = translated.strip()
    if target_language != "th":
        return translated

    translated = re.sub(r"(?<!\S)นาย\s+", "Mr. ", translated)
    translated = re.sub(r"(?<!\S)(?:นางสาว|นาง)\s+", "Ms. ", translated)

    thai_range = "\\u0E00-\\u0E7F"
    unique_terms = sorted(
        {term.strip() for term in glossary_terms if term.strip()},
        key=len,
        reverse=True,
    )
    for term in unique_terms:
        if not (
            re.fullmatch(f"[{thai_range}]", term[0])
            and re.fullmatch(f"[{thai_range}]", term[-1])
        ):
            continue
        escaped = re.escape(term)
        translated = re.sub(
            rf"(?<=[{thai_range}])\s+{escaped}",
            term,
            translated,
        )
        translated = re.sub(
            rf"{escaped}\s+(?=[{thai_range}])",
            term,
            translated,
        )

    translated = re.sub(r"[ \t]*;[ \t]*", " ", translated)
    translated = re.sub(r"[ \t]+[-—–][ \t]+", " ", translated)
    translated = re.sub(r"[ \t]{2,}", " ", translated)
    translated = re.sub(r"[ \t]+\n", "\n", translated)
    translated = re.sub(r"\n[ \t]+", "\n", translated)
    return translated.strip()


def _request_json(request: urllib.request.Request) -> object:
    try:
        with urllib.request.urlopen(request, timeout=12) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:200]
        if exc.code == 429:
            retry_after = 0.0
            try:
                retry_after = float(exc.headers.get("Retry-After", "0"))
            except (AttributeError, TypeError, ValueError):
                pass
            raise _RateLimitError(max(0.0, min(300.0, retry_after))) from exc
        raise TranslationError(f"Translation service error ({exc.code}): {detail}") from exc
    except (urllib.error.URLError, TimeoutError) as exc:
        raise TranslationError(f"Could not reach the translation service: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise TranslationError("Translation service returned invalid data.") from exc
