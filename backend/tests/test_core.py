"""MemGraph core unit tests: Ebbinghaus curve, BM25/RRF, sensitivity guard, model config."""

import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
os.environ["MEMGRAPH_DISABLE_EXTERNAL_INFRA"] = "1"


class TestEbbinghausCurve:
    from app.memory.manager import EbbinghausCurve, MemoryItem

    def test_retention_rate_fresh_and_decay(self):
        now = time.time()
        fresh = self.EbbinghausCurve.retention_rate(now, now, 0.5, 0)
        old = self.EbbinghausCurve.retention_rate(now - 72 * 3600, now - 72 * 3600, 0.5, 0)
        assert fresh > 0.95
        assert fresh > old

    def test_core_layer_retains_much_longer(self):
        now = time.time()
        old_t = now - 240 * 3600
        core_rate = self.EbbinghausCurve.retention_rate(old_t, old_t, 0.6, 0, layer=1)
        regular_rate = self.EbbinghausCurve.retention_rate(old_t, old_t, 0.6, 0, layer=3)
        assert core_rate > regular_rate

    def test_core_memory_does_not_decay_importance(self):
        now = time.time()
        m = self.MemoryItem(
            id="core1",
            content="核心记忆",
            importance=0.9,
            layer=1,
            created_at=now - 5000 * 3600,
            last_accessed=now - 5000 * 3600,
        )
        assert self.EbbinghausCurve.decay_importance(m) == 0.9


class TestRetrieverPrimitives:
    def test_bm25_chinese_and_english(self):
        from app.memory.retriever import BM25Retriever

        docs = [
            ("d1", "用户在南京读计算机研究生，熟悉 FastAPI 和 LangGraph"),
            ("d2", "用户喜欢每周三晚上打羽毛球"),
            ("d3", "用户养了一只叫奶茶的布偶猫"),
        ]
        bm25 = BM25Retriever(docs)
        hits = bm25.search("LangGraph FastAPI 研究生", limit=3)
        assert hits
        assert hits[0][1] == "d1"

    def test_rrf_fusion_boosts_consensus(self):
        from app.memory.retriever import rrf_fuse

        scores = rrf_fuse([["a", "b", "c"], ["b", "a", "d"]], k=60)
        assert scores["a"] == scores["b"]
        assert scores["a"] > scores["c"]
        assert scores["a"] > scores["d"]


class TestSensitivityGuard:
    def test_detects_phone_and_credentials(self):
        from app.memory.sensitivity import detect_sensitivity

        res_phone = detect_sensitivity("我的手机号是 13800138000")
        assert res_phone.is_sensitive is True
        assert res_phone.sensitivity_type == "phone"

        res_key = detect_sensitivity("我的 OpenAI key 是 sk-1234567890abcdef")
        assert res_key.is_sensitive is True
        assert res_key.sensitivity_type == "credential"

        res_addr = detect_sensitivity("我住在北京市海淀区中关村大街18号3栋502室")
        assert res_addr.is_sensitive is True
        assert res_addr.sensitivity_type == "address"

    def test_normal_memory_passes(self):
        from app.memory.sensitivity import detect_sensitivity

        res = detect_sensitivity("用户喜欢在周末写 Python 代码和打羽毛球")
        assert res.is_sensitive is False


class TestProviderAndModelConfig:
    def test_provider_detection(self):
        from app.core.model_config import detect_provider

        assert detect_provider("deepseek-chat", "https://api.deepseek.com/v1") == "deepseek"
        assert detect_provider("gpt-4o", "https://api.openai.com/v1") == "openai"
        assert detect_provider("glm-4-plus", "https://open.bigmodel.cn/api/paas/v4") == "zhipu"
        assert detect_provider("qwen-plus", "https://dashscope.aliyuncs.com/compatible-mode/v1") == "qwen"
        assert detect_provider("x", "https://api.siliconflow.cn/v1") == "siliconflow"
        assert detect_provider("custom-model", "https://example.com/v1") == "other"

    def test_model_profile_prefix_match(self):
        from app.core.model_config import get_model_profile

        assert "extra_body" in get_model_profile("deepseek-v4-flash")
        assert get_model_profile("unknown-xyz-model") == {}


class TestEmotionAndMemoryItem:
    def test_emotion_context_flip(self):
        from app.memory.manager import EmotionAnalyzer, EmotionType

        emo, _ = EmotionAnalyzer.analyze("我一直很喜欢她但是表白被拒绝了")
        assert emo == EmotionType.SAD

    def test_memory_item_roundtrip(self):
        from app.memory.manager import EmotionType, MemoryCategory, MemoryItem

        item = MemoryItem(
            id="m1",
            content="用户在南京读研",
            emotion=EmotionType.HOPEFUL,
            category=MemoryCategory.GOAL,
            importance=0.85,
            layer=1,
            tags=["南京", "读研"],
        )
        restored = MemoryItem.from_dict(item.to_dict())
        assert restored.id == item.id
        assert restored.content == item.content
        assert restored.layer == 1
        assert restored.emotion == EmotionType.HOPEFUL
