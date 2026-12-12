#!/usr/bin/env python3
"""Create a separate local server profile. Never start, stop or probe a model."""
import argparse
import json
import os
from pathlib import Path
import sys
import shlex

from prepare import ROOT, verify


def check_path(path, description, *, directory=False, executable=False):
    if not path or not (path.is_dir() if directory else path.is_file()):
        raise ValueError(f"{description} is missing: {path}")
    if executable and not os.access(path, os.X_OK):
        raise ValueError(f"{description} is not executable: {path}")
    return str(path.resolve())


def make_profile(opts):
    work = opts.work.resolve()
    tree = work / "Strata"
    verify(tree, "after")
    terminal = tree / "terminal"
    sys.path.insert(0,str(terminal))
    from serve.video_runtime import NativeVideoRuntime
    from serve.qwen4_kind import is_qwen4, is_strata_build
    engine = check_path(work / "engine/strata", "Patched GGUF executable", executable=True)
    reader = check_path(work / "cpu/strata-vision-own", "Image reader", executable=True)
    worker = check_path(work / opts.encoder / ("strata-vision-video-"+opts.encoder),
                        "Native video worker", executable=True)
    private = work / "local"
    private.mkdir(mode=0o700,exist_ok=True)
    media = private / "media"
    media.mkdir(mode=0o700,exist_ok=True)
    if private.is_symlink() or media.is_symlink() or media.resolve().parent != private:
        raise ValueError("Use a private local staging directory without symlinks")
    if opts.profile:
        if any((opts.pack, opts.dense, opts.ple, opts.tokenizer, opts.expert_profile)):
            raise ValueError("Supply a profile or the individual model paths")
        cfg = json.loads(opts.profile.read_text(encoding="utf-8-sig"))
        if not is_qwen4(cfg) or is_strata_build(cfg) or cfg.get("backend","cuda") != "cuda":
            raise ValueError("Expected a single Qwen4 GGUF CUDA run config for strata")
        args = cfg.get("args")
        if not isinstance(args,list) or "--pack" not in args or "--vision" not in args:
            raise ValueError("The base profile needs --pack and the bare --vision switch")
        if any(f in args for f in ("--batch","--split","--replicas","--batch-groups")):
            raise ValueError("Use a solo GGUF profile without batching or replicas")
        if not Path(cfg.get("cwd") or ".").is_absolute():
            raise ValueError("Use an absolute cwd in the base profile")
        base = Path(cfg["cwd"])
        cfg["tokenizer"] = check_path(base / cfg["tokenizer"], "Tokenizer", directory=True)
        vision = cfg.get("vision") or {}
        model = check_path(base / vision["model"], "Vision model")
        mmproj = check_path(opts.mmproj or base / vision["mmproj"], "Vision projector")
        # Never copy commands, credentials, hooks, remote addresses or app settings.
        cfg = {key:cfg[key] for key in ("arch","cwd","tokenizer","args","model_name",
               "drafting","gpu","lib_dirs","backend") if key in cfg}
    else:
        model = check_path(opts.dense,"Dense GGUF")
        mmproj = check_path(opts.mmproj,"Vision projector")
        args = ["--pack",check_path(opts.pack,"Expert pack",directory=True),
                "--native",model,"--native-dense-gguf",model,"--ple-gguf",check_path(opts.ple,"PLE GGUF")]
        if opts.expert_profile:
            args += ["--expert-profile",check_path(opts.expert_profile,"Expert profile")]
        args += ["--expert-cache","auto","--prefill","4096","--vram-reserve-mib",str(opts.reserve_mib),
                 "--kv","int8","--spec","2","--max-context",str(opts.context),"--vision"]
        cfg = {"arch":"qwen4exp_q4_lite","cwd":str(terminal),"model_name":"qwen4-video",
               "tokenizer":check_path(opts.tokenizer,"Tokenizer",directory=True),
               "args":args,"gpu":0,"lib_dirs":[],"drafting":"off","backend":"cuda"}
    if cfg.get("gpu",0) != 0:
        raise ValueError("This example uses the first GPU. Use a single-GPU profile on device 0.")
    cfg.update(exe=engine, host="127.0.0.1", port=opts.port, model_management=False,
               idle_unload=0, fit_max_tokens=False, log=str(private/"server.log"),
               vision={"exe":reader,"mmproj":mmproj,"model":model,"gpu":False,"max_tokens":1024},
               native_video={"enabled":True,"worker":worker,"backend":opts.encoder,
                   "media_root":str(media),"mmproj":mmproj,"adaptive":{"enabled":opts.adaptive}})
    NativeVideoRuntime.from_config(cfg)
    return cfg, private / "video.json", terminal / "serve/server.py"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=ROOT / ".work")
    parser.add_argument("--encoder", choices=("cpu","cuda"), default="cpu")
    parser.add_argument("--adaptive", action="store_true", help="Enable experimental model-directed inspection")
    parser.add_argument("--port", type=int, default=8095)
    parser.add_argument("--profile", type=Path, help="Local Strata Qwen4 GGUF server JSON with absolute paths")
    for option in ("pack","dense","ple","tokenizer","mmproj","expert-profile"):
        parser.add_argument("--"+option,type=Path)
    parser.add_argument("--context",type=int,default=32768,help="New profiles only")
    parser.add_argument("--reserve-mib",type=int,default=6144,help="New profiles only")
    args = parser.parse_args()
    if not 1024 <= args.port <= 65535 or not 8192 <= args.context <= 1048576 or args.reserve_mib < 1:
        parser.error("Check the port, context and VRAM reserve")
    os.umask(0o077)
    try:
        cfg, output, server = make_profile(args)
        with output.open("x", encoding="utf-8") as file:
            json.dump(cfg,file,ensure_ascii=False,indent=2)
            file.write("\n")
    except FileExistsError:
        parser.error("Profile already exists. Move it aside before reconfiguring.")
    except (ValueError, KeyError, OSError, TypeError) as exc:
        parser.error(str(exc))
    print("New profile:", output)
    print("Run manually on an idle machine:")
    print(shlex.join([sys.executable,str(server),"--engine","strata","--config",str(output),
                      "--host","127.0.0.1","--port",str(args.port)]))


if __name__ == "__main__":
    main()
