"""Unit tests for per-request thinking_budget, reasoning_budget, and answer_reserve (mw00#2148 / #2109)."""

import threading
import unittest
from pathlib import Path

from serve.frontend import ChatTemplate, openai_to_messages
from serve.responses import normalize_request
from serve.server import (ByteTokenizer, Service, StrataEngine,
                          request_answer_reserve, request_think_budget)

ROOT = Path(__file__).resolve().parent.parent


class DsTok(ByteTokenizer):
    SPECIALS = ByteTokenizer.SPECIALS + [
        "<｜begin▁of▁sentence｜>", "<｜end▁of▁sentence｜>",
        "<｜User｜>", "<｜Assistant｜>", "<｜System｜>", "<think>", "</think>",
    ]
    special_tokens = {s: 256 + k for k, s in enumerate(SPECIALS)}
    special_ids = {"eos": 256 + len(ByteTokenizer.SPECIALS) + 1}
    tokens = [bytes([i]).decode("latin-1") for i in range(256)] + list(SPECIALS)


class CapturingEngine:
    def __init__(self, tok, reply="</think>Done."):
        self.tok = tok
        self.max_context = 131072
        self.info = {"engine_kind": "ds4", "think_soft": 1}
        self.last = {}
        self.calls = []
        self.reply_ids = tok.encode(reply, parse_special=True) + [tok.special_ids["eos"]]

    def alive(self):
        return True

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        self.calls.append(dict(sampling or {}))
        for t in self.reply_ids:
            if cancel.is_set():
                return
            yield t


class TestPerRequestThinkingBudget(unittest.TestCase):
    def setUp(self):
        self.tok = DsTok()
        self.tpl = ChatTemplate(ROOT / "tools/ds4/chat_template.jinja")

    def test_helpers_and_validation(self):
        self.assertIsNone(request_think_budget({}))
        self.assertIsNone(request_answer_reserve({}))
        self.assertEqual(request_think_budget({"thinking_budget": 512}), 512)
        self.assertEqual(request_think_budget({"reasoning_budget": 256}), 256)
        self.assertEqual(request_think_budget({"thinking_budget": 256, "reasoning_budget": 256.0}), 256)
        self.assertEqual(request_think_budget({"thinking_budget": 0}), 0)
        self.assertEqual(request_answer_reserve({"answer_reserve": 1024}), 1024)
        with self.assertRaises(ValueError):
            request_think_budget({"thinking_budget": 100, "reasoning_budget": 200})
        for bad in (True, -1, 1.5, "256", 999999):
            with self.assertRaises(ValueError):
                request_think_budget({"thinking_budget": bad})
            with self.assertRaises(ValueError):
                request_answer_reserve({"answer_reserve": bad})

    def test_check_request_normalizes_integral_floats(self):
        eng = CapturingEngine(self.tok)
        svc = Service(eng, self.tok, self.tpl, model_name="deepseek-v4.1-flash")
        req = {"thinking_budget": 300.0, "reasoning_budget": 300.0, "answer_reserve": 500.0}
        svc.check_request(req)
        self.assertEqual(req["thinking_budget"], 300)
        self.assertEqual(req["reasoning_budget"], 300)
        self.assertEqual(req["answer_reserve"], 500)
        self.assertIs(type(req["thinking_budget"]), int)

    def test_lowered_think_budget_explicit_reserve(self):
        hard, soft = Service.lowered_think_budget(32768, 3072, 1, answer_reserve=1024)
        self.assertEqual(soft, 2047)
        self.assertEqual(hard, 2559)
        hard0, soft0 = Service.lowered_think_budget(2500, 3072, 1, answer_reserve=0)
        self.assertEqual(soft0, 2500)
        self.assertEqual(hard0, 2785)
        # tiny cap overridden by explicit answer_reserve=0
        hard_t, soft_t = Service.lowered_think_budget(600, 800, 1, answer_reserve=0)
        self.assertEqual(soft_t, 600)
        self.assertEqual(hard_t, 699)

    def test_responses_normalize_forwards_fields(self):
        out = normalize_request({
            "model": "m",
            "input": "hello",
            "thinking_budget": 512,
            "reasoning_budget": 512,
            "answer_reserve": 256,
        })
        self.assertEqual(out["thinking_budget"], 512)
        self.assertEqual(out["reasoning_budget"], 512)
        self.assertEqual(out["answer_reserve"], 256)

    def test_service_run_overrides_without_mutating_server_default(self):
        for field in ("thinking_budget", "reasoning_budget"):
            with self.subTest(field=field):
                eng = CapturingEngine(self.tok)
                svc = Service(eng, self.tok, self.tpl, model_name="deepseek-v4.1-flash")
                svc.think_budget = 32768
                req = {"messages": [{"role": "user", "content": "hi"}], field: 256, "max_tokens": 3072}
                svc.check_request(req)
                m, t, kw = openai_to_messages(req, deepseek=True)
                ids, thinking, mnew = svc.prepare(m, t, kw, 3072)
                list(svc.run(ids, thinking, t, mnew, req, cancel=threading.Event()))
                self.assertEqual(eng.calls[0]["_think_soft"], 256)
                self.assertEqual(eng.calls[0]["_think_budget"], 768)
                keys = StrataEngine.sampling_keys(eng.calls[0])
                self.assertIn("think_soft=256", keys)
                self.assertIn("think_budget=768", keys)
                self.assertEqual(svc.think_budget, 32768)

    def test_zero_disables_and_answer_reserve_works_when_default_zero(self):
        eng0 = CapturingEngine(self.tok)
        svc0 = Service(eng0, self.tok, self.tpl, model_name="deepseek-v4.1-flash")
        svc0.think_budget = 32768
        req0 = {"messages": [{"role": "user", "content": "hi"}], "thinking_budget": 0, "max_tokens": 3072}
        svc0.check_request(req0)
        m, t, kw = openai_to_messages(req0, deepseek=True)
        ids, thinking, mnew = svc0.prepare(m, t, kw, 3072)
        list(svc0.run(ids, thinking, t, mnew, req0, cancel=threading.Event()))
        self.assertNotIn("_think_budget", eng0.calls[0])
        self.assertEqual(svc0.think_budget, 32768)

        eng1 = CapturingEngine(self.tok)
        svc1 = Service(eng1, self.tok, self.tpl, model_name="deepseek-v4.1-flash")
        svc1.think_budget = 0
        req1 = {"messages": [{"role": "user", "content": "hi"}], "answer_reserve": 2048, "max_tokens": 8192}
        svc1.check_request(req1)
        m, t, kw = openai_to_messages(req1, deepseek=True)
        ids, thinking, mnew = svc1.prepare(m, t, kw, 8192)
        list(svc1.run(ids, thinking, t, mnew, req1, cancel=threading.Event()))
        self.assertEqual(eng1.calls[0]["_think_soft"], 6143)
        self.assertEqual(svc1.think_budget, 0)

    def test_think_budget_max_does_not_raise_explicit_request_budget(self):
        eng = CapturingEngine(self.tok)
        svc = Service(eng, self.tok, self.tpl, model_name="deepseek-v4.1-flash")
        svc.think_budget = 32768
        svc.think_budget_max = 65536
        req = {"messages": [{"role": "user", "content": "hi"}], "thinking_budget": 256,
               "max_tokens": 90000, "reasoning_effort": "max"}
        svc.check_request(req)
        m, t, kw = openai_to_messages(req, deepseek=True)
        ids, thinking, mnew = svc.prepare(m, t, kw, 90000)
        list(svc.run(ids, thinking, t, mnew, req, cancel=threading.Event()))
        self.assertEqual(eng.calls[0]["_think_soft"], 256)
        self.assertEqual(eng.calls[0]["_think_budget"], 768)


if __name__ == "__main__":
    unittest.main()
