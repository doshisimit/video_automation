import unittest
from pipeline import format_ass_time, create_padded_canvas
import torch

class TestPipeline(unittest.TestCase):
    def test_format_ass_time(self):
        # 0 seconds
        self.assertEqual(format_ass_time(0.0), "0:00:00.00")
        # 1.5 seconds
        self.assertEqual(format_ass_time(1.5), "0:00:01.50")
        # 1 hour, 1 minute, 1 second, 12 centiseconds
        self.assertEqual(format_ass_time(3661.12), "1:01:01.12")
        # rounding
        self.assertEqual(format_ass_time(1.999), "0:00:02.00")

    def test_create_padded_canvas_exists(self):
        self.assertTrue(callable(create_padded_canvas))

if __name__ == "__main__":
    unittest.main()
