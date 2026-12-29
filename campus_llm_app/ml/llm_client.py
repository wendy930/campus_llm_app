"""国内开源大模型统一调用层(OpenAI 兼容协议, 仅用标准库)。

支持后端:
  mock       离线规则实现, 无网络也能跑通全流程(默认)
  dashscope  通义千问 Qwen 系列(阿里云百炼, OpenAI 兼容模式)
  deepseek   DeepSeek 系列(深度求索, 开源权重 + 官方 API)
  zhipu      智谱 GLM 系列(GLM-4 / GLM-4-9B 开源权重)
  local      本地 vLLM / Ollama 部署的开源模型(Qwen2.5-7B-Instruct 等)

环境变量:
  LLM_BACKEND=local LLM_BASE_URL=http://127.0.0.1:8000/v1 LLM_MODEL=Qwen2.5-7B-Instruct
  LLM_API_KEY=sk-xxx
"""
import json
import math
import os
import re
import time
import urllib.error
import urllib.request

import recommend_explainer as RE

PROFILES = {
    "dashscope": ("https://dashscope.aliyuncs.com/compatible-mode/v1", "qwen2.5-7b-instruct"),
    "deepseek": ("https://api.deepseek.com/v1", "deepseek-chat"),
    "zhipu": ("https://open.bigmodel.cn/api/paas/v4", "glm-4-9b-chat"),
    "local": ("http://127.0.0.1:8000/v1", "Qwen2.5-7B-Instruct"),
    "ollama": ("http://127.0.0.1:11434/v1", "qwen2.5:7b"),
}

EVIDENCE_PAT = re.compile(r"[\u4e00-\u9fa5]{2,8}(?:资料|答案|微信|论文|宿舍|身份证|手机号|住址)")
ALLOWED_LABELS = frozenset({"normal", "ad", "abuse", "privacy"})
REQUIRED_MODERATION_FIELDS = ("label", "confidence", "evidence")
DEFAULT_MAX_RETRIES = 2
DEFAULT_BACKOFF_BASE = 0.1
EVIDENCE_CLAUSE_PAT = re.compile(r"[^，。！？；,!?;.\n]+")
EVIDENCE_CUES = {
    "ad": re.compile(r"微信|代写|刷单|返利|代理|免费领|低价出售|包过|日结|私聊|领取资料|资料领取"),
    "abuse": re.compile(r"脑子有问题|脑子|笑死|滚出去|滚|丢人|没上过学|搞不明白|都不懂|也配|配问|不配"),
    "privacy": re.compile(r"身份证号|身份证|手机号|家庭住址|住址|钥匙|密码|验证码|银行卡"),
}


class ModerationOutputError(ValueError):
    """审核后端输出不是合法 JSON 或不满足审核结果字段约定。"""

    def __init__(self, code, message):
        super().__init__(message)
        self.code = code
        self.message = message


def parse_moderation_payload(raw):
    """解析并校验审核模型返回的 JSON 文本，只保留三个约定字段。

    code 为 ``invalid_json`` 表示无法解析出 JSON 对象；为 ``schema_invalid``
    表示字段缺失、类型错误、标签不在枚举内或置信度越界。
    """
    if not isinstance(raw, str):
        raise ModerationOutputError("invalid_json", "model output is not text")
    text = raw.strip()
    if not text:
        raise ModerationOutputError("invalid_json", "empty model output")
    try:
        obj = json.loads(text)
    except ValueError:
        # 兼容模型在 JSON 对象前后附带说明文字；若完整文本是合法 JSON 但根节点
        # 非对象（如数组），则直接进入 schema_invalid，不用花括号切片绕过校验。
        start, end = text.find("{"), text.rfind("}")
        if start < 0 or end < start:
            raise ModerationOutputError("invalid_json", "no JSON object found")
        try:
            obj = json.loads(text[start:end + 1])
        except (TypeError, ValueError) as exc:
            raise ModerationOutputError("invalid_json", f"JSON decode failed: {exc}") from exc
    if not isinstance(obj, dict):
        raise ModerationOutputError("schema_invalid", "JSON root must be a JSON object")
    missing = [key for key in REQUIRED_MODERATION_FIELDS if key not in obj]
    if missing:
        raise ModerationOutputError("schema_invalid", f"missing fields: {', '.join(missing)}")

    label = obj["label"]
    if not isinstance(label, str) or label not in ALLOWED_LABELS:
        raise ModerationOutputError("schema_invalid", "label must be one of normal/ad/abuse/privacy")

    confidence = obj["confidence"]
    if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
        raise ModerationOutputError("schema_invalid", "confidence must be a number")
    if not math.isfinite(confidence) or not 0.0 <= confidence <= 1.0:
        raise ModerationOutputError("schema_invalid", "confidence must be within [0, 1]")

    evidence = obj["evidence"]
    if not isinstance(evidence, str):
        raise ModerationOutputError("schema_invalid", "evidence must be a string")

    # 仅保留稳定业务字段，避免模型附加的任意键污染审核记录。
    return {"label": label, "confidence": float(confidence), "evidence": evidence}


def _post_json(url, payload, api_key, timeout=30):
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json",
                 "Authorization": f"Bearer {api_key}"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def extract_evidence(text, label):
    """从原文中抽取出触发该标签的证据片段。

    返回值始终是输入 ``text`` 的连续子串（空输入除外）。``normal`` 返回去除
    首尾空白的原文本身作为已审阅文本；其他标签优先返回包含该类线索词的原句
    分句，从而保留触发词所在的上下文；若未找到已知线索词，则回退为整段原文，
    不再使用固定长度前缀，也不再依赖模型自行给出的证据文本。
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    stripped = text.strip()
    if not stripped:
        return ""
    if label == "normal":
        return stripped
    cue_pattern = EVIDENCE_CUES.get(label)
    if cue_pattern is not None:
        for clause in EVIDENCE_CLAUSE_PAT.finditer(text):
            candidate = clause.group(0).strip()
            if candidate and cue_pattern.search(candidate):
                return candidate
    return stripped


class LLMClient:
    def __init__(self, backend=None, base_url=None, model=None, api_key=None,
                 max_retries=None, backoff_base=None):
        self.backend = (backend or os.getenv("LLM_BACKEND", "mock")).lower()
        default_url, default_model = PROFILES.get(self.backend, PROFILES["mock"] if "mock" in PROFILES else PROFILES["local"])
        self.base_url = (base_url or os.getenv("LLM_BASE_URL") or default_url).rstrip("/")
        self.model = model or os.getenv("LLM_MODEL") or default_model
        self.api_key = api_key or os.getenv("LLM_API_KEY", "EMPTY")
        self.max_retries = DEFAULT_MAX_RETRIES if max_retries is None else int(max_retries)
        self.backoff_base = DEFAULT_BACKOFF_BASE if backoff_base is None else float(backoff_base)
        if self.max_retries < 0:
            raise ValueError("max_retries must be >= 0")
        if not math.isfinite(self.backoff_base) or self.backoff_base < 0:
            raise ValueError("backoff_base must be a finite number >= 0")
        self.calls = 0
        self.last_chat_meta = {"degraded": False, "degrade_reason": None, "attempts": 0}
        self.last_error = None
        self.last_explain_meta = {
            "grounded": False, "model_output_accepted": False,
            "used_fallback": False, "degraded": False, "validation": "not_called",
        }

    def _sleep_before_retry(self, retry_index):
        """指数退避：retry_index 从 0 开始，依次等待 base、2*base、4*base..."""
        delay = self.backoff_base * (2 ** retry_index)
        if delay > 0:
            time.sleep(delay)

    # ---------- 低层 ----------
    def chat(self, messages, temperature=0.2, max_tokens=512):
        if self.backend == "mock":
            self.calls += 1
            self.last_chat_meta = {"degraded": False, "degrade_reason": None, "attempts": 1}
            self.last_error = None
            return self._mock(messages)
        payload = {"model": self.model, "messages": messages,
                   "temperature": temperature, "max_tokens": max_tokens}
        total_attempts = self.max_retries + 1
        for attempt in range(total_attempts):
            self.calls += 1
            try:
                data = _post_json(f"{self.base_url}/chat/completions", payload, self.api_key)
                content = data["choices"][0]["message"]["content"]
                if not isinstance(content, str):
                    raise ValueError("model message content must be text")
                self.last_chat_meta = {"degraded": False, "degrade_reason": None,
                                       "attempts": attempt + 1}
                self.last_error = None
                return content
            except (urllib.error.URLError, TimeoutError, KeyError, IndexError, TypeError, ValueError) as exc:
                self.last_error = f"{type(exc).__name__}: {exc}"
                if attempt < self.max_retries:
                    self._sleep_before_retry(attempt)
        # 重试耗尽：回退到当前离线规则后端，并保留降级原因供 moderate 输出标记。
        self.last_chat_meta = {"degraded": True, "degrade_reason": "backend_unavailable",
                               "attempts": total_attempts}
        return self._mock(messages)

    def _mock(self, messages):
        """离线替身: 用规则模拟结构化输出, 便于无 GPU 环境跑通。"""
        system = messages[0]["content"] if messages else ""
        text = messages[-1]["content"]
        if "解释生成器" in system:
            m = re.search(r"依据: (.+)$", text)
            return f"因为你关注{m.group(1) if m else '相关内容'}，所以为你推荐。"
        label = "ad" if re.search(r"微信|代写|刷单|返利|代理", text) else \
                "abuse" if re.search(r"脑子|笑死|滚|丢人|配", text) else \
                "privacy" if re.search(r"身份证|手机号|住址|钥匙", text) else "normal"
        return json.dumps({"label": label, "confidence": 0.62,
                           "evidence": EVIDENCE_PAT.search(text).group(0)
                           if EVIDENCE_PAT.search(text) else text[:8]})

    # ---------- 业务方法 ----------
    @staticmethod
    def _finalize_moderation(obj, text, degraded, degrade_reason, attempts):
        label = obj["label"]
        return {
            "label": label,
            "confidence": float(obj["confidence"]),
            "evidence": extract_evidence(text, label),
            "degraded": bool(degraded),
            "degrade_reason": degrade_reason,
            "attempts": int(attempts),
        }

    def _offline_moderation(self, text, reason, attempts):
        """重试仍失败时使用离线规则生成结果，并显式标记降级。"""
        messages = [
            {"role": "system", "content": "离线规则审核"},
            {"role": "user", "content": text},
        ]
        try:
            obj = parse_moderation_payload(self._mock(messages))
        except ModerationOutputError:
            # 理论上规则替身始终合规；若被异常篡改，仍返回稳定结构且置信度为 0。
            obj = {"label": "normal", "confidence": 0.0}
        return self._finalize_moderation(obj, text, True, reason, attempts)

    def moderate(self, text):
        """输出稳定结构化审核结果，并在失败时重试、退避和离线降级。"""
        messages = [
            {"role": "system", "content": "你是校园社群内容审核员, 只输出 JSON, "
                                          "字段为 label(normal/ad/abuse/privacy), "
                                          "confidence(0-1), evidence(原文片段)。"},
            {"role": "user", "content": text},
        ]
        total_attempts = 0
        last_reason = None
        for retry_index in range(self.max_retries + 1):
            self.last_chat_meta = {"degraded": False, "degrade_reason": None, "attempts": 0}
            raw = self.chat(messages)
            meta = self.last_chat_meta
            total_attempts += max(1, int(meta.get("attempts", 1)))
            if meta.get("degraded"):
                # chat 已耗尽传输重试并返回规则替身；仍按相同规则校验字段。
                try:
                    obj = parse_moderation_payload(raw)
                except ModerationOutputError as exc:
                    return self._offline_moderation(text, exc.code, total_attempts)
                return self._finalize_moderation(obj, text, True,
                                                 meta.get("degrade_reason") or "backend_unavailable",
                                                 total_attempts)
            try:
                obj = parse_moderation_payload(raw)
            except ModerationOutputError as exc:
                last_reason = exc.code
                if retry_index < self.max_retries:
                    self._sleep_before_retry(retry_index)
                    continue
                break
            return self._finalize_moderation(obj, text, False, None, total_attempts)
        # 模型持续输出非法结构：转入离线规则降级，保留最后一次失败原因。
        return self._offline_moderation(text, last_reason or "invalid_json", total_attempts)

    def _grounded_explain(self, user_id, item_title, reason, evidence):
        """基于结构化推荐证据生成理由，并在模型输出偏离证据时确定性回退。"""
        fallback = RE.compose_reason(item_title, evidence)
        self.last_explain_meta = {
            "grounded": True, "model_output_accepted": False,
            "used_fallback": False, "degraded": False, "validation": "not_called",
        }
        if self.backend == "mock":
            self.calls += 1
            self.last_chat_meta = {"degraded": False, "degrade_reason": None, "attempts": 1}
            self.last_error = None
            ok, detail = RE.validate_reason(fallback, evidence)
            self.last_explain_meta.update({
                "model_output_accepted": ok, "used_fallback": not ok, "validation": detail,
            })
            return fallback

        evidence_text = json.dumps(evidence, ensure_ascii=False, separators=(",", ":"))
        raw = self.chat([
            {"role": "system", "content":
                "你是推荐系统解释生成器。只能依据给定的可核验推荐证据写一句中文推荐理由，"
                "不得编造历史内容、相似度或贡献数值。推荐内容标题、每条历史贡献内容标题、"
                "相似度、贡献分、合计分及计数必须原样出现；数值保留四位小数。"
                f"全文不超过 {RE.MAX_REASON_CHARS} 字，只输出理由文本。"},
            {"role": "user", "content":
                f"用户 {user_id} 被推荐《{item_title}》，依据: {reason}\n"
                f"可核验证据(JSON): {evidence_text}"},
        ], temperature=0.1, max_tokens=192)
        candidate = " ".join(raw.strip().strip('"').split())
        ok, detail = RE.validate_reason(candidate, evidence)
        degraded = bool(self.last_chat_meta.get("degraded"))
        if ok and not degraded:
            self.last_explain_meta.update({
                "model_output_accepted": True, "validation": detail,
            })
            return candidate
        self.last_explain_meta.update({
            "used_fallback": True, "degraded": degraded,
            "validation": "backend_degraded" if degraded else detail,
        })
        return fallback

    def explain(self, user_id, item_title, reason, evidence=None):
        """生成推荐理由。

        未提供 ``evidence`` 时保持原有通用改写行为，仅用于旧调用兼容；在线
        推荐接口传入 ``recommend_explainer.build_reason_evidence`` 的结构化
        证据，此时输出必须通过锚点校验，否则回退为确定性证据表述。
        """
        if evidence is not None:
            return self._grounded_explain(user_id, item_title, reason, evidence)
        self.last_explain_meta = {
            "grounded": False, "model_output_accepted": False,
            "used_fallback": False, "degraded": False,
            "validation": "legacy_call_without_evidence",
        }
        raw = self.chat([
            {"role": "system", "content": "你是推荐系统解释生成器, 用一句中文说明推荐理由, "
                                          "不超过 40 字, 不要编造事实。"},
            {"role": "user", "content": f"用户 {user_id} 被推荐《{item_title}》, 依据: {reason}"},
        ], max_tokens=64)
        return raw.strip().strip('"')
