"""The judge of the times, without a clock: the times of a real run go in, as they were recorded and with one frame
altered, and the answer is the same on every machine.

recorded.tsv.gz holds the lines `paid`, `looks` and `time` of one run in node, just as they were written: every frame with
300 contacts or more, of which the prices are made, and the longest frame of each group."""
import gzip
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
RECORD = gzip.decompress((HERE / "recorded.tsv.gz").read_bytes()).decode("utf-8").splitlines(keepends=True)
# set down by hand and pushed up in this very frame: 772 looks, no contact read off, 2.268 ms in the middle
DEAR = ("set down by hand, pushed up", "8", "2", "3", "4")
LOOKS, MIDDLE, PAID = 772, 2.268208, 960


def altered(times, rounds, frame=DEAR):
    """The record with the times of a frame multiplied in so many of its five rounds. One that isn't there is an error."""
    out, met = [], 0
    for line in RECORD:
        row = line.rstrip("\n").split("\t")
        if row[0] == "time" and tuple(row[1:6]) == frame:
            met += 1
            row[8:] = [f"{float(t) * (times if n < rounds else 1):.6f}" for n, t in enumerate(row[8:])]
            line = "\t".join(row) + "\n"
        out.append(line)
    if met != 1:
        raise AssertionError(f"{frame} is there {met} times")
    if sum(a != b for a, b in zip(out, RECORD, strict=True)) != 1:
        raise AssertionError(f"{frame}: not one line altered")
    return out


class Judge(unittest.TestCase):
    def judged(self, lines):
        """How it ended, its red lines, and all it said."""
        with tempfile.TemporaryDirectory() as where:
            looks, times = Path(where, "looks.tsv"), Path(where, "times.tsv")
            looks.write_text("".join(RECORD), encoding="utf-8")
            times.write_text("".join(lines), encoding="utf-8")
            run = subprocess.run([sys.executable, str(HERE / "judge.py"), str(looks), str(times)],
                                 capture_output=True, text=True, encoding="utf-8", check=False)
        return run, [line for line in run.stdout.splitlines() if line.startswith("RED")]

    def test_the_record_as_it_is_is_green(self):
        run, reds = self.judged(RECORD)
        self.assertEqual((run.returncode, reds, run.stderr), (0, [], ""))
        frames = sum(line.startswith("time\t") for line in RECORD)
        self.assertGreater(frames, 3600)
        self.assertIn(f"GREEN: {frames} frames judged, 36 groups", run.stdout)

    def test_a_dear_frame_that_takes_three_times_as_long_is_red_for_its_price_alone(self):
        self.assertLess(3 * MIDDLE, 8.0)
        run, reds = self.judged(altered(3, 5))
        self.assertEqual((run.returncode, len(reds), run.stderr), (1, 1, ""), reds)
        self.assertRegex(reds[0], r"^RED PRICE .* at 8 substeps ")
        self.assertIn(" | ".join(DEAR), reds[0].split(", from: ")[1].split(" ; "))
        # worked out here: the frame reads nothing off, so a look costs at least its time over its looks, and 960 are
        # paid with a tenth more. What is read off comes on top, never more than without the fault
        least = 1.1 * PAID * 3 * MIDDLE / LOOKS
        price = float(re.match(r"RED PRICE ([\d.]+) ms", reds[0])[1])
        self.assertGreater(least, 7.84)
        self.assertGreaterEqual(price, least - 0.001)
        plain = re.search(r"^price .* at 8 substeps .* ([\d.]+) us a contact read off, (\d+) paid", self.judged(RECORD)[0].stdout, re.M)
        self.assertLessEqual(price, least + 1.1 * int(plain[2]) * (float(plain[1]) + 0.001) / 1000)

    def test_four_times_as_long_is_red_for_the_time_too(self):
        self.assertGreater(4 * MIDDLE, 8.0)
        run, reds = self.judged(altered(4, 5))
        self.assertEqual((run.returncode, [r.split(" ")[1] for r in reds]), (1, ["TIME", "PRICE"]), reds)
        self.assertTrue(reds[0].endswith(": " + " | ".join(DEAR)), reds)

    def test_two_slow_rounds_of_five_change_nothing_and_three_do(self):
        for rounds, code in ((2, 0), (3, 1)):
            run, reds = self.judged(altered(3, rounds))
            self.assertEqual((run.returncode, len(reds)), (code, code), reds)

    def test_a_fault_that_alters_nothing_is_an_error(self):
        for times, rounds, frame in ((3, 5, (*DEAR[:4], "99")), (3, 0, DEAR), (1, 5, DEAR)):
            with self.assertRaises(AssertionError, msg=(times, rounds, frame)):
                altered(times, rounds, frame)

    def test_a_list_with_frames_missing_is_no_answer(self):
        for lines in ([], [line for line in RECORD if not line.startswith("time\tthrown\t8\t")],
                      [line for line in RECORD if line.split("\t")[1:6] != list(DEAR)]):
            run, reds = self.judged(lines)
            self.assertEqual((run.returncode, reds), (1, []))
            self.assertIn("frames timed", run.stderr)


if __name__ == "__main__":
    unittest.main()
