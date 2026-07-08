from __future__ import annotations

import unittest

from perf_tester.http_utils import get_by_path, parse_json_object, strip_json_comments


class HttpUtilsTest(unittest.TestCase):
    def test_strip_json_comments_keeps_url_strings(self) -> None:
        raw = '{"url": "https://example.com/a//b", "n": 1} // trailing'
        self.assertEqual(parse_json_object(raw, "headers")["url"], "https://example.com/a//b")

    def test_block_comments_are_removed(self) -> None:
        self.assertEqual(strip_json_comments('{"a": 1, /* x */ "b": 2}'), '{"a": 1,  "b": 2}')

    def test_get_by_path_supports_list_index(self) -> None:
        payload = {"data": {"items": [{"url": "x"}]}}
        self.assertEqual(get_by_path(payload, "data.items[0].url"), "x")


if __name__ == "__main__":
    unittest.main()
