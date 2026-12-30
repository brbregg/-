import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "ml"))
sys.path.insert(0, str(ROOT / "scripts"))

import data as D  # noqa: E402
import llm_client  # noqa: E402
import recommend as RC  # noqa: E402
import supervised as SV  # noqa: E402


class DataAndModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = D.load_all(str(ROOT / "data"))
        cls.X, cls.y, cls.vocab, cls.labels = D.build_text_matrix(cls.data["texts"])

    def test_bigram_features(self):
        X_uni, _, _, _ = D.build_text_matrix(self.data["texts"], use_bigram=False)
        self.assertEqual(X_uni.shape[1], 153)
        self.assertEqual(self.X.shape[1], 453)

    def test_context_field(self):
        path = ROOT / "data" / "context.csv"
        header = path.read_text(encoding="utf-8").splitlines()[0].split(",")
        self.assertIn("is_evening", header)
        self.assertNotIn("is_weekend", header)
        for row in self.data["context"]:
            self.assertEqual(int(row["is_evening"]), int(int(row["hour"]) >= 18))

    def test_lr_gradient_is_averaged(self):
        a = SV.LogisticRegression(lr=0.2, epochs=60, l2=0.01).fit(self.X, self.y)
        b = SV.LogisticRegression(lr=0.2, epochs=60, l2=0.01).fit(
            np.vstack([self.X, self.X]), np.concatenate([self.y, self.y]))
        self.assertLess(float(np.max(np.abs(a.w_ - b.w_))), 1e-4)

    def test_social_regularization_pulls_neighbors(self):
        W = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float32)
        R = np.zeros((2, 3), dtype=np.float32)
        model = RC.SocialMF(k=2, epochs=20, lr=0.1, alpha=0.5, seed=7).fit(R, W)
        self.assertLess(float(np.linalg.norm(model.P_[0] - model.P_[1])), 1.0)

    def test_evidence_spans_are_slices(self):
        text = "专业代写，课程资料包过，加微信"
        result = llm_client.LLMClient(backend="mock").moderate(text)
        self.assertEqual(result["label"], "ad")
        self.assertTrue(result["evidence"])
        for item in result["evidence"]:
            self.assertEqual(text[item["start"]:item["end"]], item["span"])

    def test_retry_and_fallback(self):
        class BadJSON(llm_client.LLMClient):
            def chat(self, *args, **kwargs):
                return "not-json"

        result = BadJSON(backend="mock").moderate("专业代写，加微信")
        self.assertEqual(result["attempts"], 3)
        self.assertTrue(result["degraded"])
        self.assertTrue(result["evidence"])


class ApiCoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import bench
        cls.main = bench._load_app()

    def setUp(self):
        self.main.ENGINE["cache"].clear()

    def test_recommend_excludes_seen_items(self):
        uid = "u0081"
        i = int(uid[1:]) - 1
        model = self.main._build_recommend(uid, 10, self.main.ENGINE["S"])
        self.assertEqual(len(model), 10)
        self.assertTrue(all(self.main.R[i, int(j[1:]) - 1] == 0
                            for j in [item["item_id"] for item in model]))

    def test_cache_and_recompute_consistent(self):
        first = self.main.recommend("u0081", k=10).content
        second = self.main.recommend("u0081", k=10).content
        third = self.main.recommend("u0081", k=10, nocache=1).content
        self.assertEqual(first, second)
        self.assertEqual(first, third)
        self.assertGreaterEqual(self.main.ENGINE["cache_hit"], 1)


if __name__ == "__main__":
    unittest.main()
