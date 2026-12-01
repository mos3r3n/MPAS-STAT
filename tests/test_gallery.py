"""Every figure of the documentation gallery is drawn from synthetic data.

Runs the model-space and observation-space pipelines end to end (about
three minutes) and copies the figures into docs/gallery/, where the
documentation picks them up. Set MPAS_STAT_SKIP_GALLERY=1 to skip, or
MPAS_STAT_GALLERY_NO_COPY=1 to leave docs/gallery/ untouched.
"""
import os
import shutil
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import gallery  # noqa: E402


@unittest.skipIf(os.environ.get("MPAS_STAT_SKIP_GALLERY") == "1", "MPAS_STAT_SKIP_GALLERY=1")
class TestGallery(unittest.TestCase):
    def test_every_gallery_figure_is_drawn(self):
        work = tempfile.mkdtemp(prefix="mpas_stat_gallery_")
        self.addCleanup(shutil.rmtree, work, ignore_errors=True)
        figures = gallery.build_gallery(work)
        missing = sorted(n for n, p in figures.items() if not os.path.exists(p))
        self.assertEqual(missing, [], "gallery figures not drawn")
        self.assertEqual(len(figures), len(gallery.GALLERY))
        if os.environ.get("MPAS_STAT_GALLERY_NO_COPY") != "1":
            gallery.update_docs(figures)
            for name in figures:
                self.assertTrue(os.path.exists(os.path.join(gallery.DOCS_GALLERY, f"{name}.png")))

    def test_docs_reference_only_gallery_images(self):
        """Every image the docs show has a GALLERY entry, so it gets drawn."""
        import re
        docs = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "docs")
        used = set()
        for root, _, files in os.walk(docs):
            if "_build" in root:
                continue
            for f in files:
                if f.endswith(".md"):
                    used |= set(re.findall(r"gallery/(\w+)\.png", open(os.path.join(root, f)).read()))
        self.assertTrue(used)
        self.assertEqual(sorted(used - set(gallery.GALLERY)), [])


if __name__ == "__main__":
    unittest.main()
