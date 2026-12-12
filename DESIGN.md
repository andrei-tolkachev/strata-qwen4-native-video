# Implementation and test scope

## Integration boundary

This repository carries a focused change set against [Niko1221/Strata at e1fa6a3](https://github.com/Niko1221/Strata/commit/e1fa6a33bd11fb906cc256f83fb0851dfa2f3f57). The Git tree is `0ca364e6d3313b8475bb7b404ffe8ee7b5d61f06`. The engine and the Python server use this same tree. There is no dependency on a separate application, hosted service, account or message store.

[prepare.py](prepare.py) verifies the upstream archive digest or uses a local Git archive of the exact commit. It extracts into a temporary directory, validates the preimage in [files.json](files.json), applies [the changes to existing files](patches/native-video.patch), installs the new files from [overlay](overlay), verifies all 48 final digests and then moves the tree into place. A separate copy of the upstream image reader is retained locally for regression testing.

To port this to another Strata revision, review the engine and server changes together. Build against a disposable checkout, use `git apply --check` before applying the patch, inspect the new-file destinations for conflicts, then rerun the CPU and hardware checks. A compatible wire handshake is required. Changing the revision string alone cannot establish compatibility.

## Request path

1. The Chat Completions and Responses adapters validate the video envelope. The [runtime](overlay/terminal/serve/video_runtime.py) restricts file access to the configured staging root. The [decoder](overlay/terminal/serve/video_decoder.py) opens a seekable descriptor with FFmpeg, indexes presentation timestamps, and maps the requested timeline to actual source frames.
2. The [selection planner](overlay/terminal/serve/video_contract.py) validates frame, geometry and token budgets before decoding the selection. The implicit overview is sampled, so a short event can fall between samples.
3. [Temporal pairs](overlay/terminal/serve/video_pairs.py) go to a CPU or CUDA vision worker. The second temporal weight is used for the second frame. An odd tail is padded. The worker checks the projected rows before publishing them.
4. [Prefill](overlay/terminal/serve/video_prefill.py) inserts timestamps and visual tokens and builds the typed SVE5 records. The [engine reader](overlay/engine/include/strata/core/video_prefill.hpp) validates them on the GENI path and distinguishes image records from video records. Image and video inputs can coexist.
5. The optional [adaptive controller](overlay/terminal/serve/video_adaptive.py) can inspect additional times or regions and refine a view within request budgets. The tracking path is heuristic. The initial overview works without adaptive inspection. Video, caches and leases are request-scoped.

For an explicit selection of the first second of a clip at two samples per second, replace the video part in the [request example](README.md#4-send-a-local-video) with this object.

```json
{
  "type": "input_video",
  "input_video": {
    "url": "file://scene.mp4",
    "selection": {
      "start_us": 0, "end_us": 1000000,
      "fps_num": 2, "fps_den": 1,
      "width": 256, "height": 160
    }
  }
}
```

Times are microseconds. Use an end time within the source duration and dimensions aligned to 32 pixels. The server rejects invalid explicit selections. For Responses, use `POST /v1/responses` with an `input` array and `input_text` for the text block. Use the same `input_video` block.

## Reproducible checks

The host checks build the original and modified image readers, temporal worker, GENI prefill probe and framed-stream probe. They exercise generated clips, variable frame rates, duplicate timestamps, selection, cancellation, input validation, image regression, CPU projection, local HTTP, streaming, cache limits and simulated worker errors. They use synthetic inputs. They do not measure Qwen4 answer quality.

The CPU suite passed on Linux x86-64 with Python 3.12 and 3.14 and FFmpeg 8.0.1. Each run passed 167 tests and 262 subtests, plus 16 C++ budget assertions. The fake CUDA service in the tests has its own simulated device map. A separate test checks rejection of an empty map.

### Optional checks on a free GPU

Run the following only after both builds, on a machine reserved for testing. The hardware tests use synthetic weights, CUDA and NVDEC. The normal host command deselects them.

```bash
source .work/venv/bin/activate
work="$PWD/.work"
(
  cd "$work/Strata/terminal"
  STRATA_VIDEO_CUDA_DEVICE=0 \
  STRATA_VIDEO_CUDA_TEST_BIN="$work/cuda/strata-vision-video-cuda" \
  STRATA_VIDEO_CPU_TEST_BIN="$work/cpu/strata-vision-video-cpu" \
  STRATA_VIDEO_V10_WIRE_PROBE="$work/cpu/strata-vision-video-v10-wire-probe" \
    python -m pytest -q -rs serve/test_video_v4.py::HardwareCUDA serve/test_video_v10.py::HardwareV10
)
```

For projector parity, supply a genuine matching projector and a short SDR video at least three seconds long. Use a fresh output filename on every run.

```bash
python .work/Strata/terminal/tools/qualify_video_v12.py parity \
  --cpu-worker .work/cpu/strata-vision-video-cpu \
  --cuda-worker .work/cuda/strata-vision-video-cuda \
  --mmproj /models/qwen4/mmproj-F16.gguf --video ./clip.mp4 \
  --out .work/parity.json
```

For a live adaptive test, see `python .work/Strata/terminal/tools/qualify_video_v12.py adaptive-http --help`. It expects a dedicated loopback test instance with the matching private media directory. Never run this against a shared instance.

### Known limits

- No live model or GPU was used to verify this distribution. Prior development checks on one machine passed real-projector parity and an adaptive color-order case at 1,048,576 tokens. At 131,072 tokens the model reported the wrong color order in a separate run. These are individual examples, not context-length guarantees.
- One earlier GPU run passed six of seven checks. A worker returned incomplete output in the RGB8 comparison test. Keep RGB8, worker reuse and NVDEC off until validated on the target machine. The optional hardware checks are included for reproduction.
- The native IQ pack used for development required `--spec 2` and an explicit prefill chunk. A trial with `--spec 1` failed to start. Follow the constraints of the actual pack.
- Target one local Qwen4 GGUF engine. Split engines, replicas, batching, HDR and audio are outside the supported path. GPU memory requirements depend on the weights, context, resolution and free memory at request time.
- The media root is an operator boundary. Keep it private and use trusted files. Media parsing is not an OS sandbox. The demonstration client is a local example, not a multi-user upload endpoint.
