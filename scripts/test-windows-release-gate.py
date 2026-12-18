"""Offline contract tests for the Windows release gate (no model/GPU needed)."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

FILE = Path(__file__).with_name("verify-windows-nvidia-release.py")
spec = importlib.util.spec_from_file_location("release_gate", FILE)
gate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gate)

class ReleaseGateTests(unittest.TestCase):
    def test_installer_passes_locked_to_cargo(self):
        builder = FILE.with_name("build-windows-nvidia-installer.ps1").read_text()
        self.assertIn("--ci -- --locked", builder)

    def test_output_must_be_new_and_inside_ignored_build_tree(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            gate.validate_output(root, root / "build-win" / "release-new")
            for bad in (root, root / "outside", root / "build-win"):
                with self.assertRaises(ValueError):
                    gate.validate_output(root, bad)
            exists = root / "build-win" / "existing"
            exists.mkdir(parents=True)
            with self.assertRaises(ValueError):
                gate.validate_output(root, exists)

    def test_payload_hash_checks_every_native_binary(self):
        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            native, payload = base/"native", base/"payload"
            native.mkdir(); payload.mkdir()
            for name in gate.SIDECARS:
                (native/name).write_bytes(name.encode())
                (payload/name).write_bytes(name.encode())
            records = gate.verify_sidecars(native,payload)
            self.assertEqual(len(records),3)
            (payload/"vidu_worker.dll").write_bytes(b"stale")
            with self.assertRaises(ValueError):
                gate.verify_sidecars(native,payload)

    def test_missing_and_ambiguous_installer_are_failures(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)
            with self.assertRaises(ValueError): gate.only_installer(p)
            (p/"setup.exe").write_bytes(b"x")
            self.assertEqual(gate.only_installer(p).name,"setup.exe")
            (p/"stale.exe").write_bytes(b"x")
            with self.assertRaises(ValueError): gate.only_installer(p)

    def test_failed_command_never_reports_success(self):
        import sys
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)
            with self.assertRaises(RuntimeError):
                gate.run([sys.executable,"-c","raise SystemExit(19)"],p,{},p/"failure.log",timeout=10)
            self.assertTrue((p/"failure.log").is_file())

    def test_smoke_receipt_requires_real_idle_and_speech(self):
        with tempfile.TemporaryDirectory() as d:
            f=Path(d)/"smoke.log"
            f.write_text("PASS: idle and speech in one native worker\n")
            with self.assertRaises(ValueError): gate.smoke_receipt(f)
            rows=[{"event":"ready","width":288,"height":512,"fps":24},
                  {"turn":"idle","frames":24,"unique_frames":24},
                  {"turn":"speech","frames":24,"unique_frames":24}]
            f.write_text("\n".join(json.dumps(x) for x in rows)+"\nPASS: idle and speech in one native worker\n")
            self.assertEqual(gate.smoke_receipt(f)["ready"]["width"],288)

if __name__ == "__main__":
    unittest.main()
