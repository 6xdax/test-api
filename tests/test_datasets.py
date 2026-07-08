from __future__ import annotations

import unittest

from perf_tester.datasets import apply_case_to_payload, evaluate_expected_checks, parse_cases, render_payload_template


class DatasetTest(unittest.TestCase):
    def test_parse_csv_cases(self) -> None:
        cases = parse_cases(
            "type,case_id,case_name,prompt,tags\n"
            "text,t1,hello,你好,smoke\n",
            default_type="text",
        )
        self.assertEqual(len(cases), 1)
        self.assertEqual(cases[0].case_id, "t1")
        self.assertEqual(cases[0].prompt, "你好")

    def test_apply_case_to_chat_payload(self) -> None:
        case = parse_cases(
            '{"type":"text","case_id":"t1","prompt":"讲个笑话","model_params":{"temperature":0.2}}',
            default_type="text",
        )[0]
        payload = {"model": "old", "messages": [{"role": "user", "content": "{prompt}"}], "temperature": 0}
        rendered = apply_case_to_payload(payload, case, "gpt-test")
        self.assertEqual(rendered["model"], "gpt-test")
        self.assertEqual(rendered["messages"][0]["content"], "讲个笑话")
        self.assertEqual(rendered["temperature"], 0.2)

    def test_expected_checks(self) -> None:
        case = parse_cases(
            '{"type":"image","case_id":"i1","expected_checks":{"min_outputs":2,"required_paths":["data.url"]}}',
            default_type="image",
        )[0]
        status, error = evaluate_expected_checks(case, output_count=1, payload={"data": {}})
        self.assertEqual(status, "fail")
        self.assertIn("产物数量", error)
        self.assertIn("data.url", error)

    def test_dynamic_double_brace_payload_template(self) -> None:
        case = parse_cases(
            'case_id,MODEL_NAME,PROMPT_TEXT,DURATION_VAL\n'
            'case_001,dreamina-seedance-2-0-260128,一大片白色的雏菊花田,5\n',
            default_type="video",
        )[0]
        payload = render_payload_template(
            """{
  "model": "{{MODEL_NAME}}",
  "prompt": "{{PROMPT_TEXT}}",
  "metadata": {
    "duration": {{DURATION_VAL}}
  }
}""",
            case,
        )
        self.assertEqual(payload["model"], "dreamina-seedance-2-0-260128")
        self.assertEqual(payload["metadata"]["duration"], 5)


if __name__ == "__main__":
    unittest.main()
