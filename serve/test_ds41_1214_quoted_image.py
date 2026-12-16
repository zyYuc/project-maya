"""1214 render path: a quoted '<｜deepseek_image｜>' is text (no ValueError/400)."""
import unittest
from serve.ds41_encoding import IMAGE_PLACEHOLDER, _Prompt
from serve.frontend import openai_to_messages, deepseek_images, plain_spans_for_prompt
from serve.test_ds41_conformance import ServiceIntegration, BASE, tool_call


class Quoted1214(ServiceIntegration):
    def service(self, script=""):
        svc = super().service(script)
        svc.template.deepseek_1214 = True
        assert svc._is_deepseek_1214()
        return svc

    def test_quoted_placeholder_user_tool_and_reasoning(self):
        literal = 'PLACEHOLDER = "' + IMAGE_PLACEHOLDER + '"'
        histories = [
            [{"role": "user", "content": literal}],
            BASE + [{"role": "assistant", "content": "", "tool_calls": [tool_call("a", literal)]},
                    {"role": "tool", "tool_call_id": "a", "content": literal}],
            BASE + [{"role": "assistant", "content": literal, "reasoning_content": literal},
                    {"role": "user", "content": "go on " + IMAGE_PLACEHOLDER * 2}],
        ]
        for n, history in enumerate(histories):
            with self.subTest(case=n):
                svc = self.service()
                request = {"messages": history}
                messages, tools, kwargs = openai_to_messages(request, deepseek=True)
                self.assertEqual(deepseek_images(messages), [])
                ids, _, _ = svc.prepare(messages, tools, kwargs, 100)
                self.assertNotIn(IMAGE_PLACEHOLDER, self.specials(svc, ids))
                self.assertIn(IMAGE_PLACEHOLDER, svc.tok.decode(ids))
                self.assertEqual(svc.count_tokens(request)["tokens"], len(ids))

    def test_same_ids_as_before_without_placeholder(self):
        svc = self.service()
        messages, tools, kwargs = openai_to_messages({"messages": BASE}, deepseek=True)
        ids = svc.render_ids(messages, tools, kwargs)
        p = svc.template.render(messages, tools=tools, **kwargs)
        self.assertEqual(ids, svc.tok.encode(str(p), parse_special=True, plain=plain_spans_for_prompt(p)))

    def test_unmark_prompt_moves_spans(self):
        from serve.frontend import unmark_prompt, deepseek_image_tags
        tags = deepseek_image_tags({})
        mk = next(iter(tags.values()))
        p = _Prompt("<A>x" + mk + "y<B>" + mk + "<C>", ((0, 3), (6, 9), (10, 13)))
        q = unmark_prompt(p, tags)
        self.assertEqual(str(q), "<A>x" + IMAGE_PLACEHOLDER + "y<B>" + IMAGE_PLACEHOLDER + "<C>")
        self.assertEqual([q[a:b] for a, b in q.special_spans], ["<A>", "<B>", "<C>"])


if __name__ == "__main__":
    unittest.main()
