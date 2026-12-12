# Native video for Qwen4 on Strata

[Русская инструкция](README.ru.md) · [Upstream Strata](https://github.com/Niko1221/Strata/tree/e1fa6a33bd11fb906cc256f83fb0851dfa2f3f57) · [Implementation notes](DESIGN.md)

Add local video input to **Qwen4-35B-A3B on the Strata GGUF engine**. FFmpeg decodes the original timeline. The vision tower processes temporal pairs and the engine receives typed SVE5 video records with video tokens and timestamps. Chat Completions and Responses support streaming. Audio transcription is outside the scope of this patch.

This is an experimental, independent integration for Linux x86-64. The installer builds a separate source tree from one pinned Strata revision. It leaves installed applications alone. There are no model weights or prebuilt binaries in this repository.

## 1. Try it without a GPU or weights

Use Python 3.12 or newer with venv and pip, Git, CMake 3.24+, a C++20 compiler and FFmpeg with ffprobe, the **fd input protocol**, libx264 and FFV1. The checks use a loopback HTTP server, synthetic clips, a tiny synthetic projector and a scripted engine.

```bash
git clone https://github.com/andrei-tolkachev/strata-qwen4-native-video.git
cd strata-qwen4-native-video
bash bootstrap.sh
```

Set `PYTHON=python3.12` to choose an interpreter. With an existing full Git clone of Strata, run `bash bootstrap.sh --checkout /absolute/path/to/Strata` instead. For offline source installation, supply `--archive /absolute/path/to/strata.tar.gz` with the [exact upstream archive](https://codeload.github.com/Niko1221/Strata/tar.gz/e1fa6a33bd11fb906cc256f83fb0851dfa2f3f57). Pip still needs its packages or a local wheel cache.

Expected host result is **167 passed, 7 deselected**, plus 16 C++ memory-budget checks. The seven hardware tests are separate. No model starts here. The installer refuses an existing `.work` to protect local edits. To rerun the tests use `.work/venv/bin/python build.py`.

## 2. Build the GGUF engine

Inference requires an NVIDIA GPU supported by Strata, its driver, a compatible CUDA toolkit with nvcc and cuBLAS, and a working Qwen4 GGUF pack. Standalone `strata-q4-lite` and raw `.strata` tiers use a different protocol. CPU mode below applies to the **video encoder**. The language engine still runs on CUDA.

```bash
source .work/venv/bin/activate
# Example only. Replace 89 with your GPU's CMake CUDA architecture.
python build.py --cuda-arch 89 --jobs 4
```

This compiles the patched `strata` executable and the optional CUDA video worker. Reduce `--jobs` if compilation uses too much RAM. Stop other inference jobs before launching the server.

## 3. Configure a separate server

For an existing, trusted single-GPU Qwen4 GGUF **run JSON** with `arch=qwen4exp_q4_lite`, `--pack`, bare `--vision`, absolute paths, a tokenizer and an image-reader section, use the following command. The source profile stays unchanged. Use GPU 0.

```bash
python configure.py --profile /absolute/path/to/qwen4-run.json
```

Alternatively, provide your prepared native IQ pack, dense GGUF, PLE shard, tokenizer directory and matching temporal projector. Replace the example paths with your own. The helper does not convert or download weights.

```bash
python configure.py \
  --pack /models/qwen4/pack \
  --dense /models/qwen4/trunk40.gguf \
  --ple /models/qwen4/ple-shard.gguf \
  --tokenizer /models/qwen4/tokenizer \
  --mmproj /models/qwen4/mmproj-F16.gguf
```

The second path uses INT8 KV, `--spec 2`, a 32K context and 6144 MiB reserved by default. Change these last two settings via `--context` and `--reserve-mib`. Add `--expert-profile FILE` if your pack requires one. Use the same validated set of weights and tokenizer throughout.

Start with CPU video encoding. Add `--encoder cuda` at configuration time only after checking available VRAM. Optional `--adaptive` enables model-directed reinspection, which can add generation rounds. Both features are opt-in. The helper prints the launch command and writes one private `.work/local/video.json`. Move the generated file aside before reconfiguring.

## 4. Send a local video

Launch manually on an idle machine. Use the printed port if you changed it.

```bash
.work/venv/bin/python .work/Strata/terminal/serve/server.py \
  --engine strata --config .work/local/video.json --host 127.0.0.1 --port 8095
```

In another terminal, from this repository, verify that `modalities.video` is true in `/props` and try a short SDR clip.

```bash
curl -fsS http://127.0.0.1:8095/props
.work/venv/bin/python ask_video.py ./clip.mp4 "What changes first and what happens next?"
```

The example copies your video into a private, temporary staging folder, sends a local file reference to the loopback server and removes the copy when done. If using authentication, set `STRATA_API_KEY` in both terminals. Keep credentials outside the checkout.

For your own application, put a trusted video named `scene.mp4` under `.work/local/media/` on the **server**. Send this body to `POST /v1/chat/completions`, using the actual `model_alias` from `/props`.

```json
{
  "model": "qwen4-video",
  "messages": [{"role": "user", "content": [
    {"type": "text", "text": "Describe the action in order."},
    {"type": "input_video", "input_video": {"url": "file://scene.mp4"}}
  ]}],
  "max_tokens": 512,
  "stream": false
}
```

The rooted relative locator is specific to this integration. HTTP URLs, data URLs, traversal and symlinks are rejected. Keep the server on loopback. Never use your home directory as the media root. An application accepting uploads needs its own authentication, isolation, quotas and cleanup.

## Diagnostics and rollback

- **FFmpeg dependency missing** — check `ffmpeg -protocols` and `ffprobe -protocols` for `fd` under Input. Older builds may lack it.
- **Video unavailable** — check the patched server and engine were launched together, the Qwen4 tokenizer matches, the projector has both temporal weights and batching and replicas are off.
- **GPU memory error** — try the CPU encoder or leave more free VRAM. The CUDA path refuses an unverified device mapping or insufficient memory.
- **Archive mismatch** — use the Git checkout option. No integrity check needs to be disabled.
- **Interrupted install** — keep the failed directory for inspection. If preparation finished, create or reactivate `.work/venv`, install `-r .work/Strata/terminal/requirements.txt` and `pytest>=8,<10`, then rerun `build.py`.
- **Rollback** — stop this terminal server and start your original server with its original configuration.

See [implementation and test scope](DESIGN.md) for known hardware limitations and the optional GPU test command. Distributed under the [MIT license](LICENSE), with the original Strata copyright preserved.
