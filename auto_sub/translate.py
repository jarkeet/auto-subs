"""Subtitle translation backends with batch alignment checks and fallbacks."""

from __future__ import annotations

import json
import os
import re
import time
from typing import Protocol

from urllib.parse import urlparse

import requests
from tqdm import tqdm

from .transcribe import SubtitleCue


def normalize_openai_base_url(base_url: str) -> str:
    """Normalize pasted OpenAI-compatible base URLs without breaking /api/paas/v4 etc."""
    url = str(base_url or "").strip().rstrip("/")
    if not url:
        return "https://api.openai.com/v1"
    url = re.sub(r"/chat/completions/?$", "", url)
    if not re.search(r"/v\d+$", url) and "/v1/" not in url:
        url = url + "/v1"
    return url


def _build_session(proxy_url: str | None = None) -> requests.Session:
    session = requests.Session()
    if proxy_url and proxy_url.strip():
        p = proxy_url.strip()
        session.proxies.update({"http": p, "https": p})
    return session


def _extract_json_object(content: str) -> dict:
    """Extract a JSON object from LLM output, stripping <think> tags and code fences."""
    text = re.sub(r"<think>.*?</think>", "", content or "", flags=re.DOTALL | re.IGNORECASE)
    text = re.split(r"</think>", text, flags=re.IGNORECASE)[-1]
    text = re.sub(r"<think>.*", "", text, flags=re.DOTALL | re.IGNORECASE).strip()
    blocks = re.findall(r"```(?:json)?[ \t]*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    candidates = [b.strip() for b in reversed(blocks) if "{" in b] + [text]
    for cand in candidates:
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
        m = re.search(r"\{.*\}", cand, flags=re.DOTALL)
        if m:
            try:
                obj = json.loads(m.group(0))
                if isinstance(obj, dict):
                    return obj
            except json.JSONDecodeError:
                pass
    raise ValueError(f"无法从 LLM 输出解析 JSON 对象: {str(content)[:200]!r}")


def _thinking_extra_body(base_url: str, disable_thinking: bool) -> dict | None:
    if not disable_thinking:
        return None
    host = (urlparse(base_url).hostname or "").lower()
    if host in ("api.deepseek.com", "open.bigmodel.cn"):
        return {"thinking": {"type": "disabled"}}
    return None


class Translator(Protocol):
    def translate_texts(
        self, texts: list[str], src_lang: str, tgt_lang: str
    ) -> list[str]: ...


def normalize_lang_code(lang: str) -> str:
    """Normalize Whisper/user language codes to translator codes."""
    code = (lang or "").strip().lower()
    if code in ("zh", "zh-cn", "zh_cn", "cmn", "chinese"):
        return "zh-CN"
    if code in ("zh-tw", "zh_tw", "zh-hk", "zh-hant"):
        return "zh-TW"
    if code in ("en", "en-us", "en-gb", "english"):
        return "en"
    return lang.strip() or "en"


def resolve_target_lang(src_lang: str, tgt_lang: str) -> str:
    """Automatically choose target language for bilingual Chinese-English pairs."""
    if tgt_lang and tgt_lang.lower() != "auto":
        return normalize_lang_code(tgt_lang)
    src_norm = (src_lang or "").strip().lower()
    if src_norm.startswith("zh"):
        return "en"
    return "zh-CN"


def clean_translation(text: str, tgt_lang: str) -> str:
    """Post-process translated subtitle text for readability."""
    t = re.sub(r"\s+", " ", (text or "").replace("\r", " ").replace("\n", " ")).strip()
    if tgt_lang.lower().startswith("zh"):
        # Remove stray spaces before/after Chinese fullwidth punctuation
        t = re.sub(r"\s+([，。！？；：、）》」』】])", r"\1", t)
        t = re.sub(r"([，。！？；：、（《「『【])\s+", r"\1", t)
    return t


class MyMemoryFallbackTranslator:
    """Fallback translator using deep-translator's MyMemory backend."""

    def _map_lang(self, code: str) -> str:
        c = normalize_lang_code(code)
        if c == "en":
            return "en-US"
        if c == "zh-CN":
            return "zh-CN"
        if c == "zh-TW":
            return "zh-TW"
        return c

    def translate_one(self, text: str, src_lang: str, tgt_lang: str) -> str:
        from deep_translator import MyMemoryTranslator

        src = self._map_lang(src_lang)
        tgt = self._map_lang(tgt_lang)
        translator = MyMemoryTranslator(source=src, target=tgt)
        result = translator.translate(text)
        return clean_translation(result or "", tgt_lang)


class GoogleBatchTranslator:
    """Batch Google Translate (translate_a/single) with exact line-count verification."""

    ENDPOINT = "https://translate.googleapis.com/translate_a/single"

    def __init__(
        self,
        batch_size: int = 12,
        max_batch_chars: int = 3000,
        timeout: int = 20,
        max_retries: int = 3,
        proxy_url: str | None = None,
        progress_cb=None,
        stop_event=None,
    ) -> None:
        self.batch_size = batch_size
        self.max_batch_chars = max_batch_chars
        self.timeout = timeout
        self.max_retries = max_retries
        self.progress_cb = progress_cb
        self.stop_event = stop_event
        self.session = _build_session(proxy_url)
        self.session.headers.update(
            {
                "User-Agent": (
                    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) "
                    "Chrome/128.0.0.0 Safari/537.36"
                )
            }
        )
        self.fallback = MyMemoryFallbackTranslator()

    def _call_google(self, text: str, src: str, tgt: str) -> str:
        params = {
            "client": "gtx",
            "sl": src,
            "tl": tgt,
            "dt": "t",
            "q": text,
        }
        last_err: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                resp = self.session.get(
                    self.ENDPOINT, params=params, timeout=self.timeout
                )
                resp.raise_for_status()
                payload = resp.json()
                parts = [chunk[0] for chunk in (payload[0] or []) if chunk and chunk[0]]
                return "".join(parts)
            except Exception as exc:
                last_err = exc
                time.sleep(0.8 * (2**attempt))
        raise RuntimeError(f"Google Translate request failed: {last_err}") from last_err

    def _translate_batch_safe(self, batch: list[str], src: str, tgt: str) -> list[str]:
        sanitized = [re.sub(r"[\r\n]+", " ", s).strip() for s in batch]
        if len(sanitized) == 1:
            return [self._translate_single_with_fallback(sanitized[0], src, tgt)]

        joined = "\n".join(sanitized)
        try:
            raw_out = self._call_google(joined, src, tgt)
            lines = [ln.strip() for ln in raw_out.splitlines()]
            # Drop trailing empty line caused by final newline if any
            while lines and not lines[-1]:
                lines.pop()
            if len(lines) == len(sanitized) and all(lines):
                return [clean_translation(ln, tgt) for ln in lines]
        except Exception:
            pass

        # Alignment mismatch or batch error: split recursively so cues never drift.
        mid = len(sanitized) // 2
        left = self._translate_batch_safe(sanitized[:mid], src, tgt)
        right = self._translate_batch_safe(sanitized[mid:], src, tgt)
        return left + right

    def _translate_single_with_fallback(self, text: str, src: str, tgt: str) -> str:
        if not text:
            return ""
        try:
            out = self._call_google(text, src, tgt)
            cleaned = clean_translation(out, tgt)
            if cleaned:
                return cleaned
        except Exception:
            pass

        try:
            out = self.fallback.translate_one(text, src, tgt)
            if out:
                return out
        except Exception:
            pass

        # Last-resort preservation so pipeline never silently drops text
        return text

    def translate_texts(
        self, texts: list[str], src_lang: str, tgt_lang: str
    ) -> list[str]:
        from .media import TaskCancelledError

        src = normalize_lang_code(src_lang)
        tgt = normalize_lang_code(tgt_lang)
        results: list[str] = []
        total = len(texts)

        batch: list[str] = []
        batch_chars = 0
        with tqdm(total=total, unit="条", desc="[3/5] 翻译进度", dynamic_ncols=True) as pbar:
            for text in texts:
                if self.stop_event is not None and self.stop_event.is_set():
                    raise TaskCancelledError("任务已被用户停止")
                clean = re.sub(r"[\r\n]+", " ", text).strip()
                if batch and (
                    len(batch) >= self.batch_size
                    or batch_chars + len(clean) + 1 > self.max_batch_chars
                ):
                    results.extend(self._translate_batch_safe(batch, src, tgt))
                    pbar.update(len(batch))
                    if self.progress_cb is not None:
                        self.progress_cb(len(results), total, "Google 翻译")
                    batch = []
                    batch_chars = 0
                    time.sleep(0.15)
                batch.append(clean)
                batch_chars += len(clean) + 1

            if batch:
                if self.stop_event is not None and self.stop_event.is_set():
                    raise TaskCancelledError("任务已被用户停止")
                results.extend(self._translate_batch_safe(batch, src, tgt))
                pbar.update(len(batch))
                if self.progress_cb is not None:
                    self.progress_cb(len(results), total, "Google 翻译")

        return results


class OpenAICompatibleTranslator:
    """Optional LLM translator using any OpenAI-compatible chat completions endpoint."""

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        batch_size: int = 20,
        timeout: int = 90,
        disable_thinking: bool = True,
        support_json_mode: bool = False,
        max_retries: int = 4,
        fallback_to_google: bool = False,
        proxy_url: str | None = None,
        progress_cb=None,
        stop_event=None,
    ) -> None:
        self.api_key = (
            api_key
            or os.environ.get("LLM_API_KEY")
            or os.environ.get("OPENAI_API_KEY")
            or ""
        ).strip()
        if not self.api_key:
            raise ValueError(
                "LLM 翻译需要 API Key，请在网页侧栏填写或设置 LLM_API_KEY / OPENAI_API_KEY。"
            )
        raw_base = (
            base_url
            or os.environ.get("LLM_BASE_URL")
            or os.environ.get("OPENAI_BASE_URL")
            or "https://api.openai.com/v1"
        )
        self.base_url = normalize_openai_base_url(raw_base)
        self.model = (model or os.environ.get("LLM_MODEL") or "gpt-4o-mini").strip()
        self.batch_size = batch_size
        self.timeout = timeout
        self.disable_thinking = disable_thinking
        self.support_json_mode = support_json_mode
        self.max_retries = max_retries
        self.fallback_to_google = fallback_to_google
        self.progress_cb = progress_cb
        self.stop_event = stop_event
        self.proxy_url = proxy_url
        self.session = _build_session(proxy_url)
        self.google_fallback = GoogleBatchTranslator(proxy_url=proxy_url) if fallback_to_google else None
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.total_tokens = 0

    def _build_payload(self, chunk: list[str], src: str, tgt: str) -> dict:
        payload: dict = {
            "model": self.model,
            "temperature": 0.2,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        f"You are a professional subtitle translator. Translate each item "
                        f"from {src} to natural, concise {tgt} suitable for video subtitles. "
                        "Return ONLY a JSON object of the form "
                        '{"translations": ["...", ...]} with the exact same item count.'
                    ),
                },
                {"role": "user", "content": json.dumps(chunk, ensure_ascii=False)},
            ],
        }
        if self.support_json_mode:
            payload["response_format"] = {"type": "json_object"}
        extra = _thinking_extra_body(self.base_url, self.disable_thinking)
        if extra:
            payload.update(extra)
        return payload

    def _call_batch(self, chunk: list[str], src: str, tgt: str) -> list[str]:
        from .media import TaskCancelledError

        payload = self._build_payload(chunk, src, tgt)
        last_err: Exception | None = None
        for attempt in range(self.max_retries):
            if self.stop_event is not None and self.stop_event.is_set():
                raise TaskCancelledError("任务已被用户停止")
            try:
                resp = self.session.post(
                    f"{self.base_url}/chat/completions",
                    headers={
                        "Authorization": f"Bearer {self.api_key}",
                        "Content-Type": "application/json",
                    },
                    json=payload,
                    timeout=self.timeout,
                )
                if resp.status_code == 200:
                    body = resp.json()
                    usage = body.get("usage") or {}
                    self.prompt_tokens += int(usage.get("prompt_tokens") or 0)
                    self.completion_tokens += int(usage.get("completion_tokens") or 0)
                    self.total_tokens += int(usage.get("total_tokens") or 0)
                    content = body["choices"][0]["message"]["content"]
                    parsed = _extract_json_object(content)
                    items = parsed.get("translations")
                    if not isinstance(items, list) or len(items) != len(chunk):
                        raise ValueError(
                            f"LLM 返回条数不匹配: 期望 {len(chunk)}，实际 "
                            f"{len(items) if isinstance(items, list) else 'invalid'}"
                        )
                    return [clean_translation(str(x), tgt) for x in items]

                if resp.status_code == 429 and attempt + 1 < self.max_retries:
                    retry_after = GroqSubtitleTranslator._parse_wait_seconds(resp)
                    wait_s = max(1.5, (retry_after if retry_after is not None else 3.0 * (2**attempt)))
                    tqdm.write(f"[LLM] 触发 429 限流，等待 {wait_s:.1f}s 后重试 ({attempt + 1}/{self.max_retries})...")
                    if self.stop_event is not None:
                        if self.stop_event.wait(min(wait_s, 60.0)):
                            raise TaskCancelledError("任务已被用户停止")
                    else:
                        time.sleep(min(wait_s, 60.0))
                    continue

                if resp.status_code >= 500 and attempt + 1 < self.max_retries:
                    time.sleep(2.0 * (2**attempt))
                    continue

                raise RuntimeError(f"LLM API HTTP {resp.status_code}: {resp.text[:260]}")
            except (ValueError, TaskCancelledError):
                raise
            except Exception as exc:
                last_err = exc
                if attempt + 1 < self.max_retries:
                    time.sleep(2.0 * (2**attempt))
                    continue
                raise RuntimeError(f"LLM 请求失败: {last_err}") from last_err

        raise RuntimeError(f"LLM 请求失败: {last_err}")

    def _translate_batch_safe(self, chunk: list[str], src: str, tgt: str) -> list[str]:
        from .media import TaskCancelledError

        try:
            return self._call_batch(chunk, src, tgt)
        except TaskCancelledError:
            raise
        except ValueError:
            if len(chunk) > 1:
                mid = len(chunk) // 2
                left = self._translate_batch_safe(chunk[:mid], src, tgt)
                right = self._translate_batch_safe(chunk[mid:], src, tgt)
                return left + right
            if self.google_fallback is not None:
                tqdm.write("[LLM] 单条解析失败，降级 Google 翻译")
                return self.google_fallback.translate_texts(chunk, src, tgt)
            raise
        except Exception as exc:
            if self.google_fallback is not None:
                tqdm.write(f"[LLM] 批次失败，降级 Google 翻译 ({exc})")
                return self.google_fallback.translate_texts(chunk, src, tgt)
            raise

    def translate_texts(
        self, texts: list[str], src_lang: str, tgt_lang: str
    ) -> list[str]:
        src = normalize_lang_code(src_lang)
        tgt = normalize_lang_code(tgt_lang)
        results: list[str] = []
        total = len(texts)

        with tqdm(total=total, unit="条", desc="[3/5] LLM 翻译", dynamic_ncols=True) as pbar:
            for i in range(0, total, self.batch_size):
                chunk = texts[i : i + self.batch_size]
                translated = self._translate_batch_safe(chunk, src, tgt)
                results.extend(translated)
                pbar.update(len(chunk))
                if self.progress_cb is not None:
                    self.progress_cb(len(results), total, f"{self.total_tokens} tok")

        return results


def list_llm_models(api_key: str, base_url: str, timeout: int = 15, proxy_url: str | None = None) -> list[str]:
    """Fetch available model IDs from an OpenAI-compatible `/models` endpoint."""
    norm = normalize_openai_base_url(base_url)
    session = _build_session(proxy_url)
    resp = session.get(
        f"{norm}/models",
        headers={"Authorization": f"Bearer {(api_key or '').strip()}"},
        timeout=timeout,
    )
    resp.raise_for_status()
    data = resp.json().get("data") or []
    return sorted({str(item["id"]) for item in data if isinstance(item, dict) and item.get("id")})


def test_llm_connection(
    api_key: str,
    base_url: str,
    model: str,
    disable_thinking: bool = True,
    timeout: int = 25,
    proxy_url: str | None = None,
) -> tuple[bool, str]:
    """Send a minimal JSON probe to an OpenAI-compatible chat endpoint."""
    key = (api_key or "").strip()
    if not key:
        return False, "请先填写 API Key"
    norm = normalize_openai_base_url(base_url)
    payload: dict = {
        "model": (model or "").strip(),
        "messages": [{"role": "user", "content": 'Reply strictly with JSON: {"ok": true}'}],
        "temperature": 0,
    }
    extra = _thinking_extra_body(norm, disable_thinking)
    if extra:
        payload.update(extra)

    t0 = time.monotonic()
    try:
        session = _build_session(proxy_url)
        resp = session.post(
            f"{norm}/chat/completions",
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
            json=payload,
            timeout=timeout,
        )
        elapsed_ms = int((time.monotonic() - t0) * 1000)
        if resp.status_code != 200:
            return False, f"HTTP {resp.status_code}: {resp.text[:260]}"
        body = resp.json()
        usage = body.get("usage") or {}
        comp_details = usage.get("completion_tokens_details") or {}
        reasoning_tok = comp_details.get("reasoning_tokens")
        msg = f"连接成功 ({elapsed_ms} ms，总 token: {usage.get('total_tokens', '-')})"
        if reasoning_tok and reasoning_tok > 0:
            msg += f"；提示: reasoning_tokens={reasoning_tok}，建议关闭深度思考"
        return True, msg
    except Exception as exc:
        return False, f"{type(exc).__name__}: {str(exc)[:260]}"


def test_google_translate(proxy_url: str | None = None, timeout: int = 12) -> tuple[bool, str]:
    """Verify Google Translate endpoint connectivity."""
    t0 = time.monotonic()
    try:
        tr = GoogleBatchTranslator(timeout=timeout, max_retries=2, proxy_url=proxy_url)
        out = tr._call_google("Hello world", "en", "zh-CN")
        elapsed_ms = int((time.monotonic() - t0) * 1000)
        return True, f"连接成功 ({elapsed_ms} ms): Hello world → {out}"
    except Exception as exc:
        return False, f"{type(exc).__name__}: {str(exc)[:260]}"


class GroqSubtitleTranslator:
    """Netflix-style concise subtitle translator powered by Groq's free LLM API."""

    ENDPOINT = "https://api.groq.com/openai/v1/chat/completions"

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        batch_size: int = 14,
        max_tokens: int = 480,
        temperature: float = 0.2,
        max_auto_wait_sec: float = 90.0,
        timeout: int = 45,
        proxy_url: str | None = None,
        progress_cb=None,
        stop_event=None,
    ) -> None:
        self.api_key = (api_key or os.environ.get("GROQ_API_KEY") or "").strip()
        if not self.api_key:
            raise ValueError(
                "Groq LLM 翻译需要 GROQ_API_KEY。请在网页侧栏填写或于项目根目录 .env 文件中设置 GROQ_API_KEY=..."
            )
        self.model = model or os.environ.get("GROQ_LLM_MODEL") or "qwen/qwen3.8-27b"
        self.batch_size = batch_size
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.max_auto_wait_sec = max_auto_wait_sec
        self.timeout = timeout
        self.progress_cb = progress_cb
        self.stop_event = stop_event
        self.session = _build_session(proxy_url)
        self.google_fallback = GoogleBatchTranslator(proxy_url=proxy_url)

    @staticmethod
    def _parse_wait_seconds(resp: requests.Response) -> float | None:
        for hdr in ("Retry-After", "retry-after", "x-ratelimit-reset-tokens"):
            raw = resp.headers.get(hdr)
            if not raw:
                continue
            raw = raw.strip()
            try:
                return max(0.0, float(raw))
            except ValueError:
                m_dur = re.match(r"^(?:(\d+)h)?(?:(\d+)m)?([0-9.]+)s$", raw)
                if m_dur:
                    return (
                        int(m_dur.group(1) or 0) * 3600.0
                        + int(m_dur.group(2) or 0) * 60.0
                        + float(m_dur.group(3))
                    )
        try:
            msg = str(resp.json().get("error", {}).get("message", ""))
        except Exception:
            msg = resp.text or ""
        m = re.search(r"try again in\s+(?:(\d+)h)?\s*(?:(\d+)m)?\s*([0-9.]+)s", msg, re.I)
        if m:
            return (
                int(m.group(1) or 0) * 3600.0
                + int(m.group(2) or 0) * 60.0
                + float(m.group(3))
            )
        return None

    def _build_system_prompt(self, src: str, tgt: str) -> str:
        if tgt.lower().startswith("zh"):
            return (
                "你是专业电影双语字幕译者（Netflix / TED 风格）。"
                f"请将用户 JSON 中 items 数组的每条 {src} 对话意译为自然、精炼的简体中文字幕。\n"
                "要求：\n"
                "1. 每条尽量控制在 18 个汉字以内（绝对不超过 22 字），删去无意义的口语废词（如 you know / I mean / sort of）。\n"
                "2. 忠实原意，金融与科技词汇准确地道（如 Bridgewater→桥水、hedge fund→对冲基金、leverage→杠杆、AI bubble→AI 泡沫、I'm cheap→我比较抠门/不想买贵）。\n"
                "3. context 仅作前后文参考，不要翻译 context。\n"
                '4. 仅返回严格 JSON 对象：{"translations": ["...", ...]}，数组长度必须与 items 完全一致。'
            )
        return (
            f"You are a professional Netflix-style subtitle translator. Translate each item in `items` "
            f"from {src} into concise, natural {tgt} (aim for <= 48 chars per cue). "
            "Use `context` only for terminology consistency; do not translate `context`. "
            'Return ONLY valid JSON: {"translations": ["...", ...]} with the exact same length as `items`.'
        )

    def _call_groq_llm(
        self,
        chunk: list[str],
        context: list[dict[str, str]],
        src: str,
        tgt: str,
    ) -> list[str]:
        payload: dict[str, object] = {
            "model": self.model,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "messages": [
                {"role": "system", "content": self._build_system_prompt(src, tgt)},
                {
                    "role": "user",
                    "content": json.dumps(
                        {"context": context, "items": chunk},
                        ensure_ascii=False,
                    ),
                },
            ],
            "response_format": {"type": "json_object"},
        }
        if "qwen" in self.model.lower():
            payload["reasoning_effort"] = "none"

        last_err: Exception | None = None
        for attempt in range(4):
            try:
                resp = self.session.post(
                    self.ENDPOINT,
                    headers={
                        "Authorization": f"Bearer {self.api_key}",
                        "Content-Type": "application/json",
                    },
                    json=payload,
                    timeout=self.timeout,
                )
                if resp.status_code == 200:
                    content = resp.json()["choices"][0]["message"]["content"]
                    parsed = json.loads(content)
                    items = parsed.get("translations")
                    if not isinstance(items, list) or len(items) != len(chunk):
                        raise ValueError(
                            f"LLM count mismatch: got {len(items) if isinstance(items, list) else 'invalid'} "
                            f"for {len(chunk)}"
                        )
                    return [clean_translation(str(x), tgt) for x in items]

                if resp.status_code == 429:
                    wait_sec = self._parse_wait_seconds(resp)
                    if wait_sec is not None and wait_sec > self.max_auto_wait_sec:
                        raise RuntimeError(f"Groq LLM quota wait too long ({wait_sec:.0f}s)")
                    sleep_for = max(1.5, (wait_sec if wait_sec is not None else 4.0 * (2**attempt)) + 1.0)
                    tqdm.write(f"[Groq LLM] 触发速率限制 (429)，等待 {sleep_for:.1f}s 后重试...")
                    time.sleep(sleep_for)
                    continue

                if resp.status_code >= 500 and attempt < 3:
                    time.sleep(2.0 * (2**attempt))
                    continue

                raise RuntimeError(f"Groq LLM HTTP {resp.status_code}: {resp.text[:240]}")
            except ValueError:
                raise
            except Exception as exc:
                last_err = exc
                if attempt < 3:
                    time.sleep(2.0 * (2**attempt))
                    continue
                raise RuntimeError(f"Groq LLM request failed: {last_err}") from last_err

        raise RuntimeError(f"Groq LLM request failed: {last_err}")

    def _translate_batch_safe(
        self,
        chunk: list[str],
        context: list[dict[str, str]],
        src: str,
        tgt: str,
    ) -> list[str]:
        try:
            return self._call_groq_llm(chunk, context, src, tgt)
        except ValueError:
            if len(chunk) > 1:
                mid = len(chunk) // 2
                left = self._translate_batch_safe(chunk[:mid], context, src, tgt)
                new_ctx = [
                    {"src": s, "tgt": t} for s, t in zip(chunk[:mid], left)
                ][-2:]
                right = self._translate_batch_safe(chunk[mid:], new_ctx, src, tgt)
                return left + right
        except Exception as exc:
            tqdm.write(f"[Groq LLM] 批次降级到 Google 翻译 ({exc})")
            return self.google_fallback.translate_texts(chunk, src_lang=src, tgt_lang=tgt)

        return self.google_fallback.translate_texts(chunk, src_lang=src, tgt_lang=tgt)

    def translate_texts(
        self, texts: list[str], src_lang: str, tgt_lang: str
    ) -> list[str]:
        from .media import TaskCancelledError

        src = normalize_lang_code(src_lang)
        tgt = normalize_lang_code(tgt_lang)
        results: list[str] = []
        context: list[dict[str, str]] = []
        total = len(texts)

        with tqdm(total=total, unit="条", desc="[3/5] Groq LLM 译制", dynamic_ncols=True) as pbar:
            for i in range(0, total, self.batch_size):
                if self.stop_event is not None and self.stop_event.is_set():
                    raise TaskCancelledError("任务已被用户停止")
                chunk = texts[i : i + self.batch_size]
                translated = self._translate_batch_safe(chunk, context, src, tgt)
                results.extend(translated)
                context = [
                    {"src": s, "tgt": t} for s, t in zip(chunk, translated)
                ][-2:]
                pbar.update(len(chunk))
                if self.progress_cb is not None:
                    self.progress_cb(len(results), total, "Groq LLM")
                if i + self.batch_size < total:
                    time.sleep(0.35)

        return results


def translate_cues(
    cues: list[SubtitleCue],
    src_lang: str,
    tgt_lang: str = "auto",
    backend: str = "google",
    llm_model: str | None = None,
    api_key: str | None = None,
    base_url: str | None = None,
    disable_thinking: bool = True,
    support_json_mode: bool = False,
    fallback_to_google: bool = False,
    proxy_url: str | None = None,
    progress_cb=None,
    stop_event=None,
) -> tuple[str, list[SubtitleCue]]:
    """Translate a list of SubtitleCue items and populate `translated_text`."""
    resolved_tgt = resolve_target_lang(src_lang, tgt_lang)
    if not cues:
        return resolved_tgt, []

    translator: Translator
    if backend == "groq":
        translator = GroqSubtitleTranslator(
            api_key=api_key,
            model=llm_model,
            proxy_url=proxy_url,
            progress_cb=progress_cb,
            stop_event=stop_event,
        )
    elif backend == "llm":
        translator = OpenAICompatibleTranslator(
            api_key=api_key,
            base_url=base_url,
            model=llm_model,
            disable_thinking=disable_thinking,
            support_json_mode=support_json_mode,
            fallback_to_google=fallback_to_google,
            proxy_url=proxy_url,
            progress_cb=progress_cb,
            stop_event=stop_event,
        )
    elif backend == "google":
        translator = GoogleBatchTranslator(
            proxy_url=proxy_url,
            progress_cb=progress_cb,
            stop_event=stop_event,
        )
    else:
        raise ValueError(f"Unsupported translator backend: {backend}")

    texts = [c.source_text for c in cues]
    translated = translator.translate_texts(texts, src_lang=src_lang, tgt_lang=resolved_tgt)

    out: list[SubtitleCue] = []
    for cue, tgt_text in zip(cues, translated):
        out.append(
            SubtitleCue(
                index=cue.index,
                start=cue.start,
                end=cue.end,
                source_text=cue.source_text,
                translated_text=clean_translation(tgt_text, resolved_tgt) or cue.source_text,
            )
        )
    return resolved_tgt, out
