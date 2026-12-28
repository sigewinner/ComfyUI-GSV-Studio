# Seed-VC 44k worker

This separate GPL-3.0 worker adapts [Plachtaa/seed-vc](https://github.com/Plachtaa/seed-vc) v1 inference and modules, downloaded on 2026-12-28. Full source is included. The worker receives a JSON request and reads and writes audio files. It does not include trained character data.

Changes on 2026-12-28 include a local manifest loader, portable environment entry point, FP32 vocoder, chunk boundaries and fades, envelope alignment, pitch control and progress. Adapted modules use a local attribute dictionary, lazy DAC import, inference-only helpers, tensor-only RMVPE loading, and per-step progress without keeping intermediate solver states. The original license and upstream notices are retained. See LICENSE and Apache-2.0.txt. The model files have separate terms at the repositories and revisions recorded in weights.json.

Host project [ComfyUI-GSV-Studio](https://github.com/sigewinner/ComfyUI-GSV-Studio) by sigewinner. Original [GPT-SoVITS](https://github.com/RVC-Boss/GPT-SoVITS) by RVC-Boss and contributors. This independent extension is not an official release of either model project.
