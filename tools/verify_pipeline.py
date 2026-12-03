"""Run the solver, analyzer, and rendering regression with existing executables."""

import argparse
import csv
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parent.parent
STEPS = [0, 200, 400, 600, 800, 803]


def executable(build, name):
    return build / (f"{name}.exe" if os.name == "nt" else name)


def run(command, directory=None, env=None):
    result = subprocess.run(command, cwd=directory, env=env, capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(f"{command[0]} exited {result.returncode}\n"
                           f"{result.stdout}{result.stderr}")
    return result


def csv_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


class GrainPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temporary = tempfile.TemporaryDirectory(prefix="phasefield-regression-")
        cls.addClassCleanup(temporary.cleanup)
        cls.work = Path(temporary.name)
        cls.analyzer = executable(cls.build, "phasefield_grains")
        cls.renderer = ROOT / "tools" / "render_grain_tracking.py"
        cls.archive = cls.work / "archive"
        cls.reference = cls.work / "cpu_reference"
        config = (ROOT / "test_case" / "phasefield.in").read_text()
        cls.fixture_outputs = {}
        for solver in ("cpu", "omp", "cuda"):
            folder = cls.work / solver
            folder.mkdir()
            (folder / "phasefield.in").write_text(config)
            run([executable(cls.build, f"phasefield_{solver}")], folder,
                {**os.environ, "OMP_NUM_THREADS": "4"})
            cls.fixture_outputs[solver] = folder / "output"

        case = cls.work / "case"
        case.mkdir()
        tracked = config
        for axis in ("nx", "ny", "nz"):
            tracked = tracked.replace(f"{axis} = 16", f"{axis} = 64")
        tracked = tracked.replace("steps = 160", "steps = 803").replace("seed = 7", "seed = 1")
        (case / "phasefield.in").write_text(
            tracked + "\nsnapshot_interval = 200\nsnapshot_fields = true\n"
            "snapshot_orientations = true\norientation_min_eta = 0.55\n")
        run([executable(cls.build, "phasefield_cuda")], case)
        cls.output = case / "output"
        run([cls.analyzer, "track", cls.output, cls.archive, "--export-steps", "all"])
        run([sys.executable, ROOT / "tools" / "track_grains.py", cls.output,
             "--output", cls.reference, "--min-eta", ".55"])

    def test_solver_reference(self):
        cpu, omp, cuda = (self.fixture_outputs[key] / "final_eta.f32"
                          for key in ("cpu", "omp", "cuda"))
        self.assertEqual(cpu.read_bytes(), omp.read_bytes())
        run([executable(self.build, "phasefield_compare"), cpu, cuda, "--q", "20", "--tol", "1e-5"])
        run([executable(self.build, "phasefield_compare"),
             ROOT / "test_case/expected/final_eta.f32", cpu, "--q", "20", "--tol", "1e-5"])

    def test_runtime_orientation_counts(self):
        template = (ROOT / "test_case" / "phasefield.in").read_text()
        for axis, size in (("nx", 9), ("ny", 7), ("nz", 5)):
            template = template.replace(f"{axis} = 16", f"{axis} = {size}")
        template = template.replace("steps = 160", "steps = 37")
        for q in (1, 7, 24, 127, 256, 257):
            with self.subTest(q=q):
                outputs = []
                for solver in ("cpu", "cuda"):
                    directory = self.work / f"q{q}_{solver}"
                    directory.mkdir()
                    (directory / "phasefield.in").write_text(template.replace("q = 20", f"q = {q}"))
                    run([executable(self.build, f"phasefield_{solver}")], directory)
                    outputs.append(directory / "output" / "final_eta.f32")
                self.assertEqual(outputs[1].stat().st_size, 9 * 7 * 5 * q * 4)
                run([executable(self.build, "phasefield_compare"), *outputs,
                     "--q", str(q), "--tol", "1e-5"])

    def test_cuda_strategy_combinations(self):
        case_template = (ROOT / "test_case" / "phasefield.in").read_text()
        for axis, n in (("nx", 35), ("ny", 9), ("nz", 3)):
            case_template = case_template.replace(f"{axis} = 16", f"{axis} = {n}")
        case_template = case_template.replace("q = 20", "q = 7").replace("steps = 160", "steps = 13")
        case_template += ("\nsnapshot_interval = 4\nsnapshot_fields = true\n"
                          "snapshot_orientations = true\norientation_min_eta = 0\n")
        solver = executable(self.build, "phasefield_cuda")

        def solve(name, options):
            case = self.work / name
            case.mkdir()
            (case / "phasefield.in").write_text(case_template + options)
            run([solver], case)
            return case / "output"

        expected = None
        strategies = ("two_pass", "block_fused", "cell_fused", "tiled")
        for layout in ("aos", "soa"):
            for strategy in strategies:
                with self.subTest(layout=layout, update=strategy):
                    output = solve(f"{layout}_{strategy}",
                                   f"cuda_layout = {layout}\ncuda_update = {strategy}\ncuda_threads = 64\n")
                    summary = (output / "run_summary.txt").read_text()
                    self.assertIn(f"cuda_layout={layout}\n", summary)
                    self.assertIn(f"cuda_update={strategy}\n", summary)
                    fields = {f.name: f.read_bytes() for f in output.iterdir()
                              if f.suffix in (".f32", ".i8", ".pgm")}
                    if expected is None:
                        expected = fields
                    self.assertEqual(expected, fields)
        legacy = solve("legacy_fused_soa", "cuda_kernel = fused_soa\ncuda_threads = 64\n")
        self.assertEqual((legacy / "final_eta.f32").read_bytes(), expected["final_eta.f32"])

        final_snapshot = solve("final_snapshot", "write_field = false\ncuda_layout = soa\n"
                               "cuda_update = cell_fused\n")
        self.assertFalse((final_snapshot / "final_eta.f32").exists())
        self.assertEqual((final_snapshot / "snapshot_00000013.f32").read_bytes(),
                         expected["final_eta.f32"])
        archive = self.work / "final_snapshot_archive"
        run([self.analyzer, "track", final_snapshot, archive, "--export-steps", "all"])
        self.assertEqual([int(r["step"]) for r in csv_rows(archive / "volume_frames.csv")],
                         [0, 4, 8, 12, 13])

    def test_cuda_tracking_matches_cpu(self):
        self.assertEqual([int(r["step"]) for r in csv_rows(self.archive / "volume_frames.csv")], STEPS)
        settings = dict(line.split("=", 1) for line in
                        (self.archive / "tracking_parameters.txt").read_text().splitlines())
        self.assertEqual(settings["grid"], "64x64x64")
        self.assertEqual(settings["q"], "20")
        self.assertAlmostEqual(float(settings["min_eta"]), .55)
        self.assertEqual(settings["min_voxels"], "8")
        self.assertEqual(settings["min_overlap"], "1")
        events = csv_rows(self.archive / "events.csv")
        self.assertTrue(events)
        self.assertEqual(events, csv_rows(self.reference / "events.csv"))
        for step in STEPS:
            with self.subTest(step=step):
                labels = np.fromfile(self.archive / f"grain_ids_{step:08d}.i64", dtype="<i8")
                expected = np.load(self.reference / f"grain_ids_{step:08d}.npy", allow_pickle=False)
                np.testing.assert_array_equal(labels.reshape(expected.shape), expected)
                if step != STEPS[-1]:
                    field = np.fromfile(self.output / f"snapshot_{step:08d}.f32",
                                        dtype="<f4").reshape(-1, 20)
                    self.assertTrue(np.isfinite(field).all())
                    winners = np.where(field.max(axis=1) >= np.float32(.55),
                                       field.argmax(axis=1), -1).astype(np.int8)
                    self.assertEqual(winners.tobytes(),
                                     (self.output / f"snapshot_{step:08d}.i8").read_bytes())

    def test_direct_and_saved_rendering(self):
        direct, saved = self.work / "direct", self.work / "saved"
        sections = ["--slice", "xy:32", "--slice", "yz:29"]
        run([sys.executable, self.renderer, self.output, direct, "--analyzer", self.analyzer, *sections])
        run([sys.executable, self.renderer, self.archive, saved, "--from-tracking", *sections],
            env={**os.environ, "PATH": ""})
        for file in direct.rglob("*"):
            if file.is_file():
                self.assertEqual(file.read_bytes(), (saved / file.relative_to(direct)).read_bytes(),
                                 file.name)
        for plane in ("xy_32", "yz_29"):
            section = saved / plane
            self.assertEqual(sorted(file.name for file in (section / "frames").glob("*.png")),
                             [f"step_{step:08d}.png" for step in STEPS])
            with Image.open(section / "grain_tracking.gif") as animation:
                self.assertEqual(animation.n_frames, len(STEPS))

    def test_periodic_run_connections(self):
        shape = (3, 4, 7)
        tags = np.full(shape, -1, dtype=np.int8)
        expected = np.zeros(shape, dtype=np.int32)
        groups = [
            (0, [(0, 0, x) for x in range(1, 5)] + [(0, 1, x) for x in range(1, 5)]
             + [(2, 0, x) for x in range(2, 6)] + [(0, 3, x) for x in range(3, 6)]),
            (0, [(1, 2, 6)]),
            (1, [(0, 2, 0), (0, 2, 6)]),
        ]
        for orientation, group in groups:
            label = min(np.ravel_multi_index(coordinate, shape) for coordinate in group) + 1
            for coordinate in group:
                tags[coordinate] = orientation
                expected[coordinate] = label
        source, prefix = self.work / "periodic.i8", self.work / "periodic"
        tags.tofile(source)
        run([self.analyzer, source, "7", "4", "3", "2", prefix, "0.5", "1"])
        labels = np.fromfile(self.work / "periodic_labels.i32", dtype="<i4").reshape(shape)
        np.testing.assert_array_equal(labels, expected)

    def test_invalid_slice_does_not_publish_report(self):
        output = self.work / "invalid"
        result = subprocess.run([sys.executable, self.renderer, self.archive, output,
                                 "--from-tracking", "--slice", "xz:64"],
                                capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("outside the saved grid", result.stderr)
        self.assertFalse(output.exists())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path)
    GrainPipeline.build = parser.parse_args().build.resolve()
    unittest.main(argv=[sys.argv[0]], verbosity=2)
