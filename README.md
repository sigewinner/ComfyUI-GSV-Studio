---
license: mit
tags:
- comfyui
- gpt-sovits
- text-to-speech
- voice-conversion
---

# GPT-SoVITS Studio for ComfyUI

An unofficial port of [GPT-SoVITS](https://github.com/RVC-Boss/GPT-SoVITS) by **RVC-Boss and contributors** to modular ComfyUI nodes. This package connects ComfyUI to the original Windows runtime. It includes code and three editable workflows. No voices, audio or model weights are distributed here.

[Source repository](https://github.com/sigewinner/ComfyUI-GSV-Studio) · [Example workflows](https://github.com/sigewinner/ComfyUI-GSV-Studio/tree/main/example_workflows)

## Installation on Windows

1. Install ComfyUI with PyTorch and a frontend supporting subgraphs, native audio and primitive nodes. Use the upstream GPT-SoVITS v2Pro Windows portable build (20250604, NVIDIA). Keep its runtime and tools together.
2. Place this repository directly in `ComfyUI/custom_nodes/ComfyUI_GSV_Studio`. Check that `__init__.py` is directly inside that folder. Keep only one installation.
3. From the ComfyUI portable root run `.\python_embeded\python.exe -m pip install -r .\ComfyUI\custom_nodes\ComfyUI_GSV_Studio\requirements.txt`. For a virtual environment use its Python instead.
4. Set the Windows user environment variable `GSV_PORTABLE` to the trusted extracted GPT-SoVITS directory containing `runtime/python.exe` and `GPT_SoVITS`. Alternatively put `GPT-SoVITS-v2pro-20250604-nvidia50` next to the ComfyUI folder. Restart ComfyUI from a new terminal and refresh your browser.
5. Drag one of the JSON files below onto the canvas. Read the guide on the left. Select local inputs before running. Use only voices and recordings you have permission to use. Only load trusted checkpoints.

## Workflows

| Open | Inputs | Result |
| --- | --- | --- |
| [01 Voice Training](example_workflows/GPT-SoVITS-01-Voice-Training.json) | Single speaker recording and a new character name | Saved voice in `models/gpt_sovits/` |
| [02 Song Cover](example_workflows/GPT-SoVITS-02-Song-Cover.json) | Song and saved voice | Mixed audio in `output/audio/gsv/cover_*.flac` |
| [03 Text to Speech](example_workflows/GPT-SoVITS-03-Text-to-Speech.json) | Script and saved voice | Speech in `output/audio/gsv/tts/` |

Open the train or convert subgraph to adjust individual stages. For a new voice, complete 01 and refresh the voice list before 02 or 03. Reduce batch size to 1 for low VRAM. If the runtime cannot be found, check GSV_PORTABLE. For missing nodes check the startup log and update ComfyUI.


Training and song conversion use native Load Audio and Trim Audio Duration. The native loader lists top-level input files. Set start_index to 0 and duration to 86400 for full recordings up to 24 hours. Zero duration is invalid.

Voice Training: Review Dataset defaults to Full training. For transcript inspection only, choose Review only before running. Save Voice writes a new folder under models/gpt_sovits and will not overwrite existing characters.

Song Cover: Vocal Separation outputs independent AUDIO tracks. The instrumental goes directly to its own volume node and Merge Audio. The vocal branch can be previewed, saved or replaced with native audio nodes. Connect another Load Audio to reference_audio to override the character reference. To save a solo vocal, wire Singing Voice Conversion directly to Save Audio (Advanced). For video, use native Load Video, Trim Video and Get Video Components, then connect the audio output to Vocal Separation.

Old workflow IDs remain available for loading legacy graphs only.

## Shared pretrained files

ComfyUI/models/gpt_sovits/pretrained is shared with Anomalous_TTS. Keep characters next to pretrained. On the first feature extraction, training or conversion, Studio checks the 14 v2 family files. Missing files are copied from the legacy folder or the portable installation first, then fetched from a pinned lj1995/GPT-SoVITS snapshot. Offline users can copy the files listed in pretrained.py. An unexpected existing file is left untouched. No download occurs on startup or during Review only.

The separate GPT-SoVITS runtime, UVR and ASR are still required. Anomalous manages its own extra language resources.

## 03 Text to Speech
Enter a script, choose a voice, then run. Output goes to output/audio/gsv/tts as FLAC. This graph uses the local GPT-SoVITS runtime directly. No TTS server or Anomalous extension is required.
Use a full training pair for best results. Auto selects the latest GPT checkpoint from the character's GPT folder and otherwise uses the v2 base. Choose Trained only to require a pair.
The optional reference_audio socket accepts Load Audio. Use 3 to 10 seconds, set the reference language and enter its transcript under Advanced if available. Longer recordings use the first 9 seconds without a transcript. For mixed Chinese and English choose Chinese + English. For Mandarin, speech uses the same lightweight pronunciation frontend as training.


## Credits and licensing

Original project [RVC-Boss/GPT-SoVITS](https://github.com/RVC-Boss/GPT-SoVITS), copyright (c) 2024 RVC-Boss. Thanks to the upstream contributors. This independent ComfyUI integration is distributed under the [MIT License](LICENSE). The [pretrained files](https://huggingface.co/lj1995/GPT-SoVITS), external runtime, tools and any voice or dataset remain subject to their own terms.
