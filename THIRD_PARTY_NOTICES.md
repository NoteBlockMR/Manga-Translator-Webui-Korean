# Third-party components

The optional `scripts/audit_koharu_layout.py` audit uses `mayocream/koharu-layout-highres` (Copyright 2026 Mayo Takanashi, Apache-2.0) and RF-DETR 1.7.0 (Roboflow, Apache-2.0). Model weights are not included in the source archive. Its model card, LICENSE and NOTICE are available at https://huggingface.co/mayocream/koharu-layout-highres. The audit loads the pinned safetensors file directly and retains RF-DETR's official box/score postprocessing.

Voice preset text and character/intimate-delivery rules were imported at the user's
request from their local `LMRPGTranslator-Python-main` project: `lmt_core/personality_presets.json`,
`lmt_core/translate/api.py`, `lmt_core/translate/voice_profiles.py`, and
`recovered-0.3.0-source/electron/renderer/app.js`. The bundled snapshot is
`manga_translator/voice_presets.json`; it records hashes of the preset sources.
No game data, saved character profiles, credentials, or configuration was copied.
Upstream ownership and license terms for these texts remain applicable.

This source archive does not bundle pretrained weights, Python packages, AMD drivers,
Ollama binaries, user fonts, or manga files. Setup downloads dependencies separately.

| Component | Source and license information |
| --- | --- |
| Ultralytics | https://github.com/ultralytics/ultralytics — AGPL-3.0 / separate enterprise licensing |
| Speech bubble model | https://huggingface.co/kitsumed/yolov8m_seg-speech-bubble — model card: GPL-3.0 |
| Manga text-line model | https://huggingface.co/ogkalu/manga-text-detector-yolov8s — source model card; pinned revision in config.py |
| Manga OCR | https://github.com/kha-white/manga-ocr and https://huggingface.co/kha-white/manga-ocr-base — Apache-2.0 |
| PP-OCRv6 medium recognition | https://huggingface.co/PaddlePaddle/PP-OCRv6_medium_rec_onnx — Apache-2.0; official model and character dictionary downloaded at the revision pinned in ppocr_v6.py |
| PP-OCRv6 medium GPU recognition | https://huggingface.co/PaddlePaddle/PP-OCRv6_medium_rec_safetensors — Apache-2.0; Transformers weights at the revision pinned in ppocr_gpu.py |
| PaddleX preprocessing / CTC decoding reference | https://github.com/PaddlePaddle/PaddleX/blob/develop/paddlex/inference/models/text_recognition/processors.py — Apache-2.0 |
| ONNX Runtime | https://github.com/microsoft/onnxruntime — MIT |
| PyTorch | https://github.com/pytorch/pytorch — BSD-style license and bundled component notices |
| ROCm | https://github.com/ROCm/TheRock — component-specific licenses |
| Transformers | https://github.com/huggingface/transformers — Apache-2.0 |
| PaddleOCR-VL-1.8-0.9B (optional) | https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.8 — Apache-2.0; pinned weights, native Transformers implementation |
| PP-OCRv6 tiny text detector | https://huggingface.co/PaddlePaddle/PP-OCRv6_tiny_det_onnx — Apache-2.0; pinned ONNX weights, CPU inference |
| Ollama | https://github.com/ollama/ollama — MIT; model licenses are separate |
| Hayai OCR v2.7 Supernova (optional) | https://huggingface.co/JustANormalTinkerer/hayai-ocr-v2.7-supernova — Apache-2.0; pinned revision 90fc61482c33858ee9ea227cd797f6fdff33345c, custom model/processor code loaded in isolated worker |
| SigLIP2 encoder config | https://huggingface.co/google/siglip2-base-patch16-naflex — Apache-2.0; configuration used by the optional Hayai encoder |
| Hy-MT2 | https://huggingface.co/tencent/Hy-MT2-7B — Apache-2.0 model card; GGUF conversion notices also apply |
| LaMa (optional) | https://github.com/saic-mdal/lama — Apache-2.0; TorchScript model hosted at https://github.com/Sanster/models/releases/tag/add_big_lama |

The optional LaMa adapter uses the documented RGB/mask TorchScript interface.
Model URL and integrity checksum are referenced from https://github.com/Sanster/IOPaint/blob/main/iopaint/model/lama.py.
Weights are downloaded on demand into the local models directory and are not included in this source archive.

Distribution and commercial use must respect the licenses of all dependencies and
selected models. This file does not replace upstream license texts or grant rights
to user-supplied manga or fonts. The included demo image was generated for this project.
