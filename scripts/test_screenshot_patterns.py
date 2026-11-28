import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image
import screenshot_patterns as screens


class GroupSelected(unittest.TestCase):
    def test_explicit_images_group_in_place_without_listing_siblings(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = [root / f"sample-{i}.png" for i in range(3)]
            for path, color in zip(paths, ("red", "blue", "red")):
                Image.new("RGB", (2, 2), color).save(path)
            before = {p: p.read_bytes() for p in paths}
            with patch.object(Path, "iterdir", side_effect=AssertionError("no discovery")):
                self.assertEqual(screens.group_selected(paths), [[1, 3], [2]])
                self.assertEqual(screens.group_selected(paths[1:]), [[1], [2]])
            self.assertEqual(list(sorted(root.iterdir())), paths)
            self.assertEqual(before, {p: p.read_bytes() for p in paths})

    def test_reject_links_and_directories(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            original = root / "sample.png"
            Image.new("RGB", (1, 1)).save(original)
            link = root / "link.png"
            link.symlink_to(original)
            for path in (link, root, root / "missing.png"):
                with self.assertRaises(ValueError):
                    screens.group_selected([path])

    def test_selection_must_be_bounded(self):
        for selection in ([], [None] * 101):
            with self.assertRaises(ValueError):
                screens.group_selected(selection)


if __name__ == "__main__":
    unittest.main()
