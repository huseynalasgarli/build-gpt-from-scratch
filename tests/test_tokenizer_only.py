import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from tokenizer import BPETokenizer


class TokenizerTests(unittest.TestCase):

    def test_round_trip(self):
        tok = BPETokenizer()
        tok.train("the cat sat on the mat. the end. " * 20, 300)
        for text in ["", "a", "the cat", "héllo wörld ə ş ç ğ ı ö ü", "emoji \U0001F600 ok", "\n\n  x"]:
            self.assertEqual(tok.decode(tok.encode(text)), text)

    def test_merge_ids_and_count(self):
        tok = BPETokenizer()
        tok.train("abababab cdcdcdcd " * 10, 270)
        self.assertEqual(len(tok.merges), len(tok.vocab) - 256)
        for k, (a, b) in enumerate(tok.merges):
            self.assertLess(a, 256 + k)          # parts exist before the merge
            self.assertLess(b, 256 + k)
            self.assertEqual(tok.vocab[256 + k], tok.vocab[a] + tok.vocab[b])

    def test_tie_rule_smallest_ids(self):
        # "ab" and "cd" both occur twice; "cd" occurs first in the text.
        tok = BPETokenizer()
        tok.train("cdabcdab", 257)
        self.assertEqual(tok.merges[0], (ord("a"), ord("b")))        # rule A4: smallest a
        tok2 = BPETokenizer()
        tok2.train("cdabcdab", 257, tie_break="first_occurrence")
        self.assertEqual(tok2.merges[0], (ord("c"), ord("d")))

    def test_non_overlapping_left_to_right(self):
        tok = BPETokenizer()
        tok.train("aaaa", 257)
        self.assertEqual(tok.merges[0], (97, 97))
        self.assertEqual(tok.encode("aaa"), [256, 97])

    def test_save_load(self):
        tok = BPETokenizer()
        tok.train("hello hello hello world " * 5, 280)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "t.json")
            tok.save(path)
            tok2 = BPETokenizer.load(path)
        self.assertEqual(tok.merges, tok2.merges)
        self.assertEqual(tok.encode("hello world"), tok2.encode("hello world"))

    def test_project_tokenizer(self):
        root = os.path.join(os.path.dirname(__file__), "..")
        tok = BPETokenizer.load(os.path.join(root, "tokenizer.json"))
        self.assertEqual(len(tok.merges), 768)
        self.assertEqual(len(tok.vocab), 1024)
        s = "First Citizen:\nBefore we proceed any further, hear me speak."
        self.assertEqual(tok.decode(tok.encode(s)), s)


if __name__ == "__main__":
    unittest.main()