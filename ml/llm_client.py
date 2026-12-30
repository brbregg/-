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
import os
import re
import time
import urllib.error
import urllib.request

PROFILES = {
    "mock": ("", "mock-rule"),
    "dashscope": ("https://dashscope.aliyuncs.com/compatible-mode/v1", "qwen2.5-7b-instruct"),
    "deepseek": ("https://api.deepseek.com/v1", "deepseek-chat"),
    "zhipu": ("https://open.bigmodel.cn/api/paas/v4", "glm-4-9b-chat"),
    "local": ("http://127.0.0.1:8000/v1", "Qwen2.5-7B-Instruct"),
    "ollama": ("http://127.0.0.1:11434/v1", "qwen2.5:7b"),
}

LABELS = ("normal", "ad", "abuse", "privacy")

EVIDENCE_PAT = re.compile(r"[\u4e00-\u9fa5]{2,8}(?:资料|答案|微信|论文|宿舍|身份证|手机号|住址)")

# 离线规则与证据抽取共用同一份线索词表，避免“判了某类却找不到依据”。
LABEL_HINTS = {
    "ad": ("微信", "代写", "刷单", "返利", "代理", "免费领", "出售", "私聊", "包过"),
    "abuse": ("脑子", "笑死", "滚出去", "丢人", "没上过学", "配问", "搞不明白"),
    "privacy": ("身份证", "手机号", "住址", "钥匙", "宿舍"),
}


def _rule_label(text):
    """离线规则替身：按线索词表判标签，供 mock 与异常降级共用。"""
    for label in ("ad", "privacy", "abuse"):
        if any(word in text for word in LABEL_HINTS[label]):
            return label
    return "normal"


def _post_json(url, payload, api_key, timeout=30):
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json",
                 "Authorization": f"Bearer {api_key}"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def extract_evidence(text, label, context=6, max_items=3):
    """从原文中抽取触发标签的证据片段，返回可回原文核对的结构化列表。

    每项为 ``{span, start, end, reason}``，并保证 ``text[start:end] == span``。
    normal 也会返回一小段原文作为“未命中线索”的说明，避免出现空证据。
    """
    text = text or ""
    if not text:
        return []

    def item(start, end, reason):
        start = max(0, start)
        end = min(len(text), end)
        return {"span": text[start:end], "start": start, "end": end, "reason": reason}

    if label == "normal":
        return [item(0, min(12, len(text)), "未命中广告/辱骂/隐私线索")]

    hits = []
    for word in LABEL_HINTS.get(label, ()):
        start = text.find(word)
        while start != -1:
            hits.append((start, start + len(word), word))
            start = text.find(word, start + 1)
    if not hits:
        return [item(0, min(12, len(text)), "线索词未命中，回退原文首段")]

    merged = []
    for start, end, word in sorted(hits):
        left, right = max(0, start - context), min(len(text), end + context)
        if merged and left <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], right)
            if word not in merged[-1][2]:
                merged[-1][2].append(word)
        else:
            merged.append([left, right, [word]])
    return [item(left, right, "命中线索：" + "、".join(words))
            for left, right, words in merged[:max_items]]


class LLMClient:
    def __init__(self, backend=None, base_url=None, model=None, api_key=None):
        self.backend = (backend or os.getenv("LLM_BACKEND", "mock")).lower()
        default_url, default_model = PROFILES.get(self.backend, PROFILES["mock"] if "mock" in PROFILES else PROFILES["local"])
        self.base_url = (base_url or os.getenv("LLM_BASE_URL") or default_url).rstrip("/")
        self.model = model or os.getenv("LLM_MODEL") or default_model
        self.api_key = api_key or os.getenv("LLM_API_KEY", "EMPTY")
        self.calls = 0
        self.fallback_hits = 0

    # ---------- 低层 ----------
    def chat(self, messages, temperature=0.2, max_tokens=512):
        self.calls += 1
        if self.backend == "mock":
            return self._mock(messages)
        payload = {"model": self.model, "messages": messages,
                   "temperature": temperature, "max_tokens": max_tokens}
        try:
            data = _post_json(f"{self.base_url}/chat/completions", payload, self.api_key)
            return data["choices"][0]["message"]["content"]
        except (urllib.error.URLError, TimeoutError, KeyError, ValueError):
            # 线上模型不可用时自动降级到离线规则，保证课堂演示不中断。
            self.fallback_hits += 1
            return self._mock(messages)

    def _mock(self, messages):
        """离线替身: 用规则模拟结构化输出, 便于无 GPU 环境跑通。"""
        system = messages[0]["content"] if messages else ""
        text = messages[-1]["content"]
        if "解释生成器" in system:
            m = re.search(r"依据: (.+)$", text)
            return f"因为你关注{m.group(1) if m else '相关内容'}，所以为你推荐。"
        label = _rule_label(text)
        return json.dumps({"label": label, "confidence": 0.62})

    # ---------- 业务方法 ----------
    def moderate(self, text, max_attempts=3):
        """返回结构化审核结果；解析失败重试，最后离线降级并标记 degraded。"""
        calls_before = self.fallback_hits
        last_err = None
        for attempt in range(1, max_attempts + 1):
            try:
                raw = self.chat([
                    {"role": "system", "content": "你是校园社群内容审核员, 只输出 JSON, "
                                                  "字段为 label(normal/ad/abuse/privacy), "
                                                  "confidence(0-1), evidence(原文片段)。"},
                    {"role": "user", "content": text},
                ])
                left, right = raw.find("{"), raw.rfind("}")
                if left < 0 or right <= left:
                    raise ValueError("响应中缺少 JSON 对象")
                obj = json.loads(raw[left:right + 1])
                label = str(obj.get("label", "")).strip().lower()
                if label not in LABELS:
                    raise ValueError(f"非法 label: {label!r}")
                confidence = min(1.0, max(0.0, float(obj.get("confidence", 0.0))))
                evidence = extract_evidence(text, label)
                if not evidence:
                    raise ValueError("无法从原文抽取证据")
                degraded = self.fallback_hits > calls_before
                return {
                    "label": label,
                    "confidence": round(confidence, 4),
                    "evidence": evidence,
                    "backend": "mock" if degraded else self.backend,
                    "model": "mock-rule" if degraded else self.model,
                    "requested_backend": self.backend,
                    "degraded": degraded,
                    "attempts": attempt,
                }
            except (ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
                last_err = exc
                if attempt < max_attempts:
                    time.sleep(0.05 * attempt)

        label = _rule_label(text)
        return {
            "label": label,
            "confidence": 0.0,
            "evidence": extract_evidence(text, label),
            "backend": "mock",
            "model": "mock-rule",
            "requested_backend": self.backend,
            "degraded": True,
            "attempts": max_attempts,
            "error": f"{type(last_err).__name__}: {last_err}",
        }

    def explain(self, user_id, item_title, reason):
        """把推荐依据改写成一句面向用户的解释。"""
        raw = self.chat([
            {"role": "system", "content": "你是推荐系统解释生成器, 用一句中文说明推荐理由, "
                                          "不超过 40 字, 不要编造事实。"},
            {"role": "user", "content": f"用户 {user_id} 被推荐《{item_title}》, 依据: {reason}"},
        ], max_tokens=64)
        return raw.strip().strip('"')