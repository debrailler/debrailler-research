# How we ran the ChatGPT comparison

We tested two private photos of embossed Braille. The ChatGPT results are from December 20, 2026 (GPT-6.2, extra-high reasoning). We asked ChatGPT to read the photos without web search because a transcription might be available online. We cannot rule out prior exposure in training.

## Offline browser timings, December 27, 2026

We ran Debrailler v4 in headless Chromium 149.0.7827.55 on Linux with an NVIDIA RTX 5080. The rectified English run and its full-frame control used [Site `1f2feb5`](https://github.com/debrailler/debrailler-site/commit/1f2feb50ecc44d32bfe1982ad648ac2199cb4792). The Russian run and the earlier English baseline used [Site `203695a`](https://github.com/debrailler/debrailler-site/commit/203695aa2bee8923797a9789065150c6b278a526). Both builds used the same reader and model pack. The reader selected WebGPU with JSPI, FP32 and graph capture.

For each series we installed the Document reader in a fresh profile, stopped the local server and restarted Chromium offline. We observed no external requests, including from workers. Each trial imported the original photo again in single-sided mode. For both pages in the table, we confirmed the suggested outline without moving any corners.

We timed the click on **Translate page** to the first animation frame with visible print text. The first scan followed the offline restart. For five warm trials we waited for GPU preparation to finish during photo review. For five more trials we clicked immediately after checking the outline. The site reports the warm medians.

| Time in milliseconds | English | Russian |
| --- | ---: | ---: |
| First scan | 1298.26 | 1496.98 |
| Warm trials | 814.90, 748.25, 765.09, 749.16, 783.03 | 947.95, 915.04, 914.19, 914.94, 934.28 |
| Warm median (range) | 765.09 (748.25–814.90) | 915.04 (914.19–947.95) |
| Immediate median (range) | 1347.86 (1314.10–1364.76) | 1514.98 (1481.25–1531.61) |
| GPU preparation during review, warm median | 657.41 | 682.43 |
| File selection to visible text, warm median | 1577.82 | 1827.91 |

The English JPEG matched the saved download byte for byte. The Russian original matched the earlier preview (sampled RGB correlation 0.997). We reconstructed print references from annotated Braille using the reader’s uncontracted English and Russian Liblouis tables, trimming line edges and preserving line breaks. All English browser runs used the same photo and print reference. We scored punctuation and spacing exactly as printed. The December 20 comparison recorded no photo or reference hashes, so we cannot verify historical byte identity. The photos and transcripts are private and unavailable for independent replay.

## English page with a clipped corner

The 3072 × 4080 photo shows a 23-line hand-embossed page (644 Braille characters including line breaks, 624 print characters). The bottom left corner was out of frame. The detector suggested a fitted outline for review. We checked all four edges and chose **Apply** without moving any handles. The reader rectified the page and used 13 tiles.

| Run | Print result | Time |
| --- | --- | --- |
| Debrailler offline in browser | 1 / 624 edit (99.8%) | 0.765 s warm median, 1.298 s first scan |
| ChatGPT with Python cropping and zoom | 1 / 624 edit (99.8%) | 7 min 29 s |
| ChatGPT with vision only | 127 / 624 edits (79.6%) after Liblouis back-translation | 13 min 44 s |

All 11 rectified reads missed the same comma at the end of line four (0.160256% print CER). Its dot was inside the fitted outline. ChatGPT with Python read the cells correctly but rendered a standalone ⠦ as a question mark instead of an opening quotation mark. We back-translated the vision-only Braille output with the same Liblouis table before scoring it against the print reference.

**Full-frame controls.** Without rectification, both builds used 22 tiles and produced 4 / 624 edits (99.4%) on all 11 reads per build. The earlier run had a 0.881 s warm median (1.516 s first scan). A fresh control on the build used for the rectified run had a 0.865 s warm median (1.518 s first scan). The fresh control also missed the comma.

**ChatGPT, Python tools allowed**

```text
Transcribe all the Braille on this page into English text. Do not use web search.
```

**ChatGPT, vision only**

```text
Transcribe all front-side Braille cells on this page into six-dot Unicode Braille (U+2800–U+283F), preserving line breaks and word spaces.
Use vision only — do not use web search, Python, or code/image-cropping tools.
Output only the Unicode Braille lines, with no explanation.
```

## Russian full page

The 4284 × 5712 photo shows all four corners of a 27-line page (687 raised cells, 800 print characters). We accepted the automatically detected corners without adjustment before tapping Translate. The browser rectified the page and used 15 tiles.

| Run | Print result | Time |
| --- | --- | --- |
| Debrailler offline in browser | 0 / 800 edits (100%) | 0.915 s warm median |
| ChatGPT with Python cropping and zoom | 0 / 800 edits (100%) after comma-spacing normalization | >4 min |
| ChatGPT with vision only | No transcript | >2 min |

The Russian score treats spacing after commas as a formatting difference. The embossed text can omit that space, while Liblouis inserts it on translation.

**ChatGPT, Python tools allowed**

```text
Transcribe the Russian Braille on this page into plain Russian text.
Keep the original line breaks and wording exactly as embossed (do not translate to English, summarize, or fix typos).
Do not use web search or external lookup. Output only the transcribed Russian text.
```

**ChatGPT, vision only**

```text
Transcribe the Russian Braille on this page into plain Russian text using vision only.
Keep the original line breaks and wording exactly as embossed (do not translate to English, summarize, or fix typos).
Do not use web search, Python, code execution, image cropping, or any other tools. Output only the transcribed Russian text.
```

## Earlier measurements, December 20, 2026

Both earlier runs used 24 tiles. On the Russian page the native iPhone 15 Pro Release build took about 0.75 s from tap to text with automatic corner detection and rectification, including 0.47 s for recognition and translation. The unrectified English page took 0.6 s on a desktop GPU and 5.3 s with four CPU threads in ONNX. We did not time the English page on an iPhone.

## Reading the numbers

Print accuracy is one minus character edit distance divided by the print reference length. We count an empty answer as a failed read. These examples cannot establish overall accuracy or isolate inference speed. In particular, the English vision-only run requested a different output format from the tool-assisted run, so that pair does not isolate the effect of tools.
