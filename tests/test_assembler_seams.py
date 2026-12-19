import unittest

from chunkscribe.assembler import iter_clean_segments
from chunkscribe.checkpoint import CheckpointStore


class FakeStore:
    segments_from_record = staticmethod(CheckpointStore.segments_from_record)

    def __init__(self, records):
        self._records = records

    def iter_chunk_records(self):
        return iter(self._records)


def seg(s, e, t):
    return {"start_sec": s, "end_sec": e, "text": t}


class AssemblerSeamTests(unittest.TestCase):
    def test_monotonic_across_seam(self):
        store = FakeStore([
            {"start_sec": 0, "overlap_leading_sec": 0, "segments": [seg(590.0, 600.2, "Hello there my friend")]},
            {"start_sec": 597.5, "overlap_leading_sec": 2.5,
             "segments": [seg(599.8, 605.0, "Next sentence begins here")]},
        ])
        out = list(iter_clean_segments(store))
        self.assertEqual(len(out), 2)
        self.assertGreaterEqual(out[1].start_sec, out[0].end_sec)
        for a, b in zip(out, out[1:]):
            self.assertGreaterEqual(b.start_sec, a.end_sec)
        for s in out:
            self.assertGreater(s.end_sec, s.start_sec)

    def test_short_repeat_kept_loop_stripped(self):
        store = FakeStore([
            {"start_sec": 0, "overlap_leading_sec": 0, "segments": [
                seg(0, 1, "Yes."), seg(1, 2, "Yes."), seg(2, 3, "Yes."), seg(3, 4, "Yes."),
                seg(4, 5, "Okay."), seg(5, 6, "Okay."),
            ]},
        ])
        texts = [s.text for s in iter_clean_segments(store)]
        self.assertEqual(texts, ["Yes.", "Yes.", "Okay.", "Okay."])


if __name__ == "__main__":
    unittest.main()
