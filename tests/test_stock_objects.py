"""stock_objects: collector zip -> GUID table -> names for blank-title
stock placements (load_simprop_names, keyword substitution)."""
import csv
import io
import json
import tempfile
import unittest
import zipfile
from pathlib import Path

import stock_objects

GUID_HEX = "2c943c169a1880438b03fdee4abc525b"
GUID_MS = "{163C942C-189A-4380-8B03-FDEE4ABC525B}"


def _csv(rows, fields):
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=fields, lineterminator="\n")
    w.writeheader()
    for r in rows:
        w.writerow(r)
    return buf.getvalue()


def make_zip(path):
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("summary.json", json.dumps({"tool_version": "1.0.0", "counts": {"objects": 2}}))
        z.writestr("objects.csv", _csv([
            {"guid_hex": GUID_HEX, "guid_ms": GUID_MS, "name": "Windsock_Generic_01", "package": "fs-base",
             "size_x_m": "1.2", "size_y_up_m": "6.5", "size_z_m": "3.0", "light_count": "1", "triangles": "800"},
            {"guid_hex": "00" * 16, "guid_ms": "", "name": "", "package": "fs-base",
             "size_x_m": "", "size_y_up_m": "", "size_z_m": "", "light_count": "0", "triangles": ""},
        ], ["guid_hex", "guid_ms", "name", "package", "size_x_m", "size_y_up_m", "size_z_m",
            "light_count", "triangles"]))
        z.writestr("simprop_containers.csv", _csv([
            {"guid_hex": "", "guid_ms": "{AA78743D-9045-4885-BAAE-F910506C950C}", "name": "SHS_Clutter_ApronLight_001",
             "package": "fs-base"}], ["guid_hex", "guid_ms", "name", "package"]))


class StockObjectsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        d = Path(self.tmp.name)
        make_zip(d / "MSFS_stock_objects_x.zip")
        objs, src = stock_objects.import_zips([d / "MSFS_stock_objects_x.zip"])
        self.table = stock_objects.write_table(objs, src, d / "msfs_stock_objects.json")
        self.objs = objs

    def tearDown(self):
        stock_objects._cache.clear()
        self.tmp.cleanup()

    def test_guid_forms(self):
        self.assertEqual(stock_objects.norm_guid(GUID_MS), GUID_HEX)
        self.assertEqual(stock_objects.norm_guid(GUID_MS.lower()), GUID_HEX)
        self.assertEqual(stock_objects.norm_guid(GUID_HEX.upper()), GUID_HEX)

    def test_import(self):
        e = self.objs[GUID_HEX]
        self.assertEqual(e["name"], "Windsock_Generic_01")
        self.assertEqual(e["size_m"], [1.2, 6.5, 3.0])
        self.assertEqual(e["lights"], 1)
        self.assertEqual(self.objs["3d7478aa45908548baaef910506c950c"]["name"], "SHS_Clutter_ApronLight_001")
        names = stock_objects.stock_names(self.table)
        self.assertNotIn("00" * 16, names)
        self.assertIn("x 6.5 x", stock_objects.describe(GUID_MS, self.table))

    def test_pipeline_uses_stock_names(self):
        import pipeline
        orig = stock_objects.DEFAULT_TABLE
        try:
            stock_objects.stock_names.__defaults__ = (self.table,)
            names = pipeline.load_simprop_names(Path(self.tmp.name) / "no_such_pkg")
            self.assertEqual(names[GUID_HEX], "Windsock_Generic_01")
            title = pipeline._placement_title({"title": "", "guid": GUID_HEX}, names)
            self.assertEqual(pipeline.resolve_library_substitution(title),
                             "lib/airport/landscape/windsock_lit.obj")
            self.assertEqual(pipeline._placement_title({"title": "Own", "guid": GUID_HEX}, names), "Own")
        finally:
            stock_objects.stock_names.__defaults__ = (orig,)

    def test_report_and_annotate(self):
        d = Path(self.tmp.name)
        (d / "pkg").mkdir()
        (d / "pkg" / "unresolved_objects.json").write_text(json.dumps({"objects": [
            {"key": GUID_HEX, "title": "", "guid": GUID_HEX, "count": 7},
            {"key": "ff" * 16, "title": "", "guid": "ff" * 16, "count": 3}]}))
        rows, st = stock_objects.coverage(d / "pkg", self.table)
        self.assertEqual((st["named_kinds"], st["named_uses"], st["uses"], st["auto_substituted"]), (1, 7, 10, 1))
        repl = d / "object_replacements.json"
        repl.write_text(json.dumps({"replacements": {GUID_HEX: {"library_path": "SKIP"}, "ab" * 16: "lib/x.obj"}}))
        self.assertEqual(stock_objects.annotate_replacements(self.table, repl), 1)
        out = json.loads(repl.read_text())["replacements"]
        self.assertEqual(out[GUID_HEX], {"library_path": "SKIP", "msfs_name": "Windsock_Generic_01",
                                         "msfs_size_m": [1.2, 6.5, 3.0]})
        self.assertEqual(out["ab" * 16], "lib/x.obj")


if __name__ == "__main__":
    unittest.main()
