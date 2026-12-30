"""#6952: a shape engine compiled with --build (strata-inkling, strata-hy4, strata-glimmer) gets code for the cards in the PC, like the Strata engine.
Its CMake step had no CMAKE_CUDA_ARCHITECTURES, so engine/cmake/backends/cuda.cmake built it for sm_120 only, and on an RTX 3090
strata-inkling launched no kernel and answered "!!!!" at ~1,000 tok/s.

Muse-Glimmer (`strata-glimmer`) is compiled from engine/src/glimmer when `--build` is passed. Without that, setup fetched the ready-made component.

    python -m unittest tools.test_setup_shape_build
"""
from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import setup  # noqa: E402
from strata_control import shape_engine  # noqa: E402

NVCC = "/usr/local/cuda-13.1/bin/nvcc"


def card(index, arch, vram=24.0):
    return {"index": index, "arch": arch, "vram_gb": vram, "name": f"card{index}"}


class ShapeEngineBuild(unittest.TestCase):
    def build(self, shape, gpu, *, hip=False, cards=(), nvcc=NVCC, platform="linux", sycl=False):
        """build_shape_engine with the commands recorded instead of run; returns (the CMake configure command, the install_build_tools mock)."""
        tools = mock.Mock(return_value=(nvcc, None))
        cmds = []
        self._last_meta = None
        with tempfile.TemporaryDirectory() as tmp:
            src, home = Path(tmp) / "engine", Path(tmp) / "terminal"
            src.mkdir()
            home.mkdir()
            (src / "CMakeLists.txt").write_text("", encoding="utf-8")
            glimmer = src / "src" / "glimmer"
            glimmer.mkdir(parents=True)
            (glimmer / "CMakeLists.txt").write_text("", encoding="utf-8")

            def fake_run(cmd, *args, **kw):
                cmds.append([str(c) for c in cmd])
                if "--build" in cmd:                   # the compile: leave the executable where the build puts it
                    exe = src / f"build-{shape}" / shape_engine.exe_name(shape)
                    exe.parent.mkdir(parents=True, exist_ok=True)
                    exe.write_text("", encoding="utf-8")

            rocm = mock.Mock(return_value=(Path("/no/such/rocm"), ["/no/such/rocm/lib"]))
            with mock.patch.object(setup, "engine_src", return_value=src), \
                    mock.patch.object(setup, "home", return_value=home), \
                    mock.patch.object(setup, "run", side_effect=fake_run), \
                    mock.patch.object(setup, "gpus", return_value=list(cards)), \
                    mock.patch.object(setup, "install_build_tools", tools), \
                    mock.patch.object(setup, "rocm_root", rocm), \
                    mock.patch.object(setup.shutil, "which", side_effect=lambda name: f"/usr/bin/{name}"), \
                    mock.patch.object(setup.sys, "platform", platform), \
                    contextlib.redirect_stdout(io.StringIO()):
                setup.build_shape_engine(shape, gpu, hip, 13, True, sycl=sycl)
                meta_path = home / f"engine-{shape}" / "BUILD.json"
                if meta_path.is_file():
                    self._last_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        return cmds[0], tools

    def test_inkling_is_built_for_the_card_in_the_pc(self):
        cfg, tools = self.build(shape_engine.INKLING_SHAPE, {"arch": 86, "archs": [86]}, cards=[card(0, 86)])
        self.assertIn("-DCMAKE_CUDA_ARCHITECTURES=86", cfg)
        self.assertIn(f"-DCMAKE_CUDA_COMPILER={NVCC}", cfg)
        self.assertEqual(tools.call_args.args[0]["archs"], [86])
        self.assertEqual(tools.call_args.args[0]["toolkit"], 13)

    def test_hy4_is_built_for_the_card_in_the_pc(self):
        cfg, _ = self.build(shape_engine.HY4_SHAPE, {"arch": 89, "archs": [89]}, cards=[card(0, 89)])
        self.assertIn("-DCMAKE_CUDA_ARCHITECTURES=89", cfg)
        self.assertIn(f"-DCMAKE_CUDA_COMPILER={NVCC}", cfg)

    def test_every_usable_card_in_the_pc_gets_code(self):
        cfg, _ = self.build(shape_engine.INKLING_SHAPE, {"arch": 86, "archs": [86]}, cards=[card(0, 86), card(1, 120, 32.0)])
        self.assertIn("-DCMAKE_CUDA_ARCHITECTURES=86;120", cfg)

    def test_windows_paths_get_forward_slashes(self):
        """#5694: CMake stops on a back-slashed CMAKE_CUDA_COMPILER, and this configure does not go through cmake_build."""
        nvcc = r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.1\bin\nvcc.exe"
        with mock.patch.object(setup, "WIN", True):
            cfg, _ = self.build(shape_engine.INKLING_SHAPE, {"arch": 86, "archs": [86]}, cards=[card(0, 86)], nvcc=nvcc)
            gcfg, _ = self.build(shape_engine.GLIMMER_SHAPE, {"arch": 86, "archs": [86]}, cards=[card(0, 86)], nvcc=nvcc)
        want = "-DCMAKE_CUDA_COMPILER=C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.1/bin/nvcc.exe"
        self.assertIn(want, cfg)
        self.assertIn(want, gcfg)

    def test_hip_gets_no_cuda_options(self):
        for shape in (shape_engine.INKLING_SHAPE, shape_engine.HY4_SHAPE):
            cfg, tools = self.build(shape, {"arch": 86, "archs": [86]}, hip=True)
            self.assertFalse([d for d in cfg if d.startswith("-DCMAKE_CUDA")], shape)
            tools.assert_not_called()

    def test_glimmer_is_built_from_its_own_tree_for_the_card(self):
        """`--build` compiles strata-glimmer from engine/src/glimmer for the cards in the PC, and does not fetch a component."""
        cfg, tools = self.build(shape_engine.GLIMMER_SHAPE, {"arch": 86, "archs": [86]}, cards=[card(0, 86)])
        source = cfg[cfg.index("-S") + 1]
        self.assertTrue(source.endswith(str(Path("src") / "glimmer")), source)
        self.assertIn("-DCMAKE_CUDA_ARCHITECTURES=86", cfg)
        self.assertIn(f"-DCMAKE_CUDA_COMPILER={NVCC}", cfg)
        self.assertIn("-DSTRATA_ENABLE_CUDA=ON", cfg)
        self.assertIn("-DSTRATA_BUILD_TESTS=OFF", cfg)
        self.assertNotIn("-DSTRATA_BUILD_GLIMMER=ON", cfg)
        self.assertNotIn("-DSTRATA_BUILD_INKLING=ON", cfg)
        self.assertEqual(tools.call_args.args[0]["archs"], [86])
        self.assertEqual(self._last_meta["source"], "local")
        self.assertEqual(self._last_meta["shape"], shape_engine.GLIMMER_SHAPE)
        self.assertEqual(self._last_meta["backend"], "cuda")
        self.assertEqual(self._last_meta["entrypoint"], shape_engine.exe_name(shape_engine.GLIMMER_SHAPE))

    def test_glimmer_hip_names_the_card_and_keeps_rocm_on_the_library_path(self):
        cfg, tools = self.build(shape_engine.GLIMMER_SHAPE, {"arch": "gfx1100", "archs": ["gfx1100"]}, hip=True)
        self.assertFalse([d for d in cfg if d.startswith("-DCMAKE_CUDA")])
        self.assertIn("-DSTRATA_ENABLE_HIP=ON", cfg)
        self.assertIn("-DCMAKE_HIP_ARCHITECTURES=gfx1100", cfg)
        self.assertIn("-DCMAKE_HIP_COMPILER=/no/such/rocm/llvm/bin/clang++", cfg)
        tools.assert_not_called()
        self.assertEqual(self._last_meta["backend"], "hip")
        self.assertEqual(self._last_meta["lib_dirs"], ["/no/such/rocm/lib"])

    def test_glimmer_metal_and_sycl_do_not_ask_for_cuda(self):
        metal, tools = self.build(shape_engine.GLIMMER_SHAPE, {"arch": 0}, platform="darwin")
        self.assertIn("-DSTRATA_ENABLE_METAL=ON", metal)
        self.assertFalse([d for d in metal if "CUDA" in d])
        tools.assert_not_called()
        self.assertEqual(self._last_meta["backend"], "metal")
        sycl, tools = self.build(shape_engine.GLIMMER_SHAPE, {"arch": 0}, sycl=True)
        self.assertIn("-DSTRATA_ENABLE_SYCL=ON", sycl)
        self.assertIn("-DCMAKE_CXX_COMPILER=icpx", sycl)
        self.assertIn("-DSTRATA_SYCL_AOT=spir64,bmg-g31,bmg-g21", sycl)
        self.assertIn("-DSTRATA_ENABLE_CUDA=OFF", sycl)
        self.assertFalse([d for d in sycl if d.startswith("-DCMAKE_CUDA") or d.endswith("CUDA=ON")])
        tools.assert_not_called()
        self.assertEqual(self._last_meta["backend"], "sycl")

    def test_glimmer_build_flag_compiles_instead_of_fetching(self):
        exe_name = shape_engine.exe_name(shape_engine.GLIMMER_SHAPE)
        with tempfile.TemporaryDirectory() as td:
            eng_dir = Path(td) / "engine-glimmer"
            eng_dir.mkdir()
            (eng_dir / exe_name).write_bytes(b"ELF")
            (eng_dir / "BUILD.json").write_text(json.dumps({
                "version": "local", "backend": "cuda", "source": "local", "shape": "glimmer",
                "entrypoint": exe_name, "lib_dirs": ["/opt/rocm/lib"],
            }), encoding="utf-8")
            setup.SHAPE_ENGINE.clear()
            setup.SHAPE_ENGINE["shape"] = shape_engine.GLIMMER_SHAPE
            built = SimpleNamespace(build=True, yes=True, backend=None)
            fetched = SimpleNamespace(build=False, yes=True, backend=None)
            try:
                with mock.patch.object(setup, "CONTROL", False), \
                        mock.patch.object(setup, "build_shape_engine", return_value=eng_dir) as compile_local, \
                        mock.patch.object(setup, "shape_engine_fetch") as fetch, \
                        mock.patch.object(setup, "cuda_lib_dirs", return_value=["/cuda/lib"]):
                    _llama, eng, meta, libs, _gpu, _vis = setup.shape_engine_step(built, {"index": 0, "arch": 86}, "none", hip=False)
                    compile_local.assert_called_once()
                    fetch.assert_not_called()
                    self.assertEqual(eng, eng_dir)
                    self.assertEqual(meta["source"], "local")
                    self.assertEqual(setup.engine_exe(eng), str(eng_dir / exe_name))
                    self.assertEqual(libs, ["/opt/rocm/lib"])
                    compile_local.reset_mock()
                    found = mock.Mock(root=str(eng_dir), version="0.1.95", backend="cuda")
                    fetch.return_value = found
                    setup.shape_engine_step(fetched, {"index": 0}, "none", hip=False)
                    compile_local.assert_not_called()
                    fetch.assert_called_once()
                with mock.patch.object(setup, "CONTROL", True), \
                        mock.patch.object(setup, "build_shape_engine") as compile_local, \
                        mock.patch.object(setup, "shape_engine_fetch", return_value=mock.Mock(root=str(eng_dir), version="0.1.95", backend="cuda")) as fetch:
                    setup.shape_engine_step(built, {"index": 0}, "none", hip=False)
                    compile_local.assert_not_called()
                    fetch.assert_called_once()
            finally:
                setup.SHAPE_ENGINE.clear()


if __name__ == "__main__":
    unittest.main()
