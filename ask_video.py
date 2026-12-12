#!/usr/bin/env python3
"""Stage one local clip for one loopback Chat Completions request, then clean it up."""
import argparse
import http.client
import json
import os
from pathlib import Path
import shutil
import tempfile

ROOT = Path(__file__).resolve().parent


def request(port, route, body=None):
    connection = http.client.HTTPConnection("127.0.0.1",port,timeout=1800)
    try:
        headers = {"Content-Type":"application/json"}
        if os.getenv("STRATA_API_KEY"):
            headers["Authorization"] = "Bearer " + os.environ["STRATA_API_KEY"]
        connection.request("POST" if body else "GET", route,
                           body=json.dumps(body).encode() if body else None, headers=headers)
        response = connection.getresponse()
        if response.status != 200:
            raise SystemExit(f"{route} returned HTTP {response.status}. Check the local server log.")
        return json.load(response)
    finally:
        connection.close()


def ask(work, source, prompt):
    cfg = json.loads((work / "local/video.json").read_text())
    root = (work / "local/media").resolve(strict=True)
    if root != work / "local/media" or str(root) != cfg["native_video"]["media_root"]:
        raise ValueError("Unexpected media directory")
    if not source.is_file() or source.stat().st_size == 0:
        raise ValueError("Choose a non-empty local video file")
    props = request(cfg["port"],"/props")
    if props.get("modalities",{}).get("video") is not True:
        raise SystemExit("Native video unavailable. Check engine, projector and /props.")
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        staged = Path(tmp)/"clip.bin"
        shutil.copyfile(source,staged)
        content = [{"type":"text","text":prompt},
                   {"type":"input_video","input_video":{"url":staged.as_uri()}}]
        result = request(cfg["port"],"/v1/chat/completions",{
            "model":props["model_alias"],"messages":[{"role":"user","content":content}],
            "max_tokens":4096 if props["modalities"].get("adaptive_video") else 512,
            "stream":False,"temperature":0,"chat_template_kwargs":{"enable_thinking":False}})
    return result["choices"][0]["message"]["content"]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("video",type=Path)
    p.add_argument("prompt",nargs="?",default="What changes in this video, in chronological order?")
    p.add_argument("--work",type=Path,default=ROOT / ".work")
    args = p.parse_args()
    print(ask(args.work.resolve(),args.video,args.prompt))
