#!/usr/bin/env python3
"""Build a native-video workspace. The default runs CPU-only checks without model weights."""
import argparse
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

from prepare import ROOT, verify


def run(*cmd, **kwargs):
    print("+", *cmd, flush=True)
    subprocess.run(list(map(str,cmd)), check=True, **kwargs)


def configure(source, dest, jobs, targets, *opts):
    run("cmake", "-S", source, "-B", dest, "-DCMAKE_BUILD_TYPE=Release", *opts)
    run("cmake", "--build", dest, "-j", jobs, "--target", *targets)


def check(work, jobs):
    tree = work / "Strata"
    verify(tree, "after")
    terminal = tree / "terminal"
    engine = tree / "engine"
    for name in ("ffmpeg","ffprobe","cmake","c++"):
        if not shutil.which(name):
            raise SystemExit("Missing dependency: "+name)
    for name in ("ffmpeg","ffprobe"):
        protocols = subprocess.check_output([name,"-hide_banner","-protocols"])
        if b"fd" not in protocols.partition(b"Output:")[0].partition(b"Input:")[2].split():
            raise SystemExit(name+" needs the seekable fd input protocol")
    run(sys.executable,"-c","import jinja2, numpy, pytest, regex")
    cpu = work / "cpu"
    baseline = work / "baseline-build"
    configure(terminal / "tools/vision/own", cpu, jobs, [
        "strata-vision-video-cpu","strata-vision-own","strata-vision-video-budget-test",
        "strata-vision-video-v10-wire-probe","strata-vision-own-cpu-test","strata-vision-own-prep-check"])
    configure(work / "baseline", baseline, jobs, ["strata-vision-own"],
              "-DSTB_DIR="+str(engine / "third_party/stb"))
    run("c++","-std=c++20","-O2","-ffunction-sections","-fdata-sections","-I",engine/"include",
        engine/"tests/q4lite/q4_video_prefill_probe.cpp",engine/"src/kernels/ngram.cpp",
        "-Wl,--gc-sections","-pthread","-o",cpu/"prefill-probe")
    run(cpu / "strata-vision-video-budget-test")
    env = {k:v for k,v in os.environ.items() if not k.startswith("STRATA_VIDEO_")}
    env.update(CUDA_VISIBLE_DEVICES="", NVIDIA_VISIBLE_DEVICES="void", PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
        STRATA_VIDEO_CPU_TEST_BIN=str(cpu / "strata-vision-video-cpu"),
        STRATA_VIDEO_IMAGE_BIN=str(cpu / "strata-vision-own"),
        STRATA_VIDEO_BASELINE_BIN=str(baseline / "strata-vision-own"),
        STRATA_VIDEO_V5_PROBE=str(cpu / "prefill-probe"),
        STRATA_VIDEO_V10_WIRE_PROBE=str(cpu / "strata-vision-video-v10-wire-probe"))
    run(sys.executable, "-B", "-c", """
import glob, pytest
class Strict:
    def pytest_sessionfinish(self, session, exitstatus):
        report = session.config.pluginmanager.getplugin('terminalreporter')
        if not report or report.stats.get('skipped') or not report.stats.get('passed'):
            session.exitstatus = 1
raise SystemExit(pytest.main(['-q','-rs', *sorted(glob.glob('serve/test_video_v*.py')),
    '-k','not HardwareCUDA and not HardwareV10'], plugins=[Strict()]))
""", cwd=terminal, env=env)


def cuda(work, jobs, arch):
    if not re.fullmatch(r"[0-9]{2,3}[af]?", arch):
        raise SystemExit("Use a numeric CMake CUDA architecture such as 89 or 120.")
    tree = work / "Strata"
    verify(tree, "after")
    architecture = "-DCMAKE_CUDA_ARCHITECTURES="+arch
    configure(tree / "engine", work / "engine", jobs, ["strata"], architecture,
        "-DSTRATA_GEOMETRY=q4_lite","-DSTRATA_ENABLE_CUDA=ON","-DSTRATA_BUILD_TESTS=OFF",
        "-DSTRATA_BUILD_HY4=OFF","-DSTRATA_BUILD_HY4_FLASH=OFF","-DSTRATA_BUILD_LING32=OFF",
        "-DSTRATA_BUILD_SPLIT=OFF","-DSTRATA_NATIVE_EXPERTS=ON")
    configure(tree / "terminal/tools/vision/own", work / "cuda", jobs,
        ["strata-vision-video-cuda","strata-vision-own"], architecture,"-DSTRATA_VIT_OWN_CUDA=ON")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, default=ROOT / ".work")
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--cuda-arch", help="Build CUDA engine and worker instead of running the CPU test suite")
    args = p.parse_args()
    if args.jobs < 1:
        p.error("--jobs must be positive")
    if args.cuda_arch:
        cuda(args.work.resolve(), args.jobs, args.cuda_arch)
    else:
        check(args.work.resolve(), args.jobs)
