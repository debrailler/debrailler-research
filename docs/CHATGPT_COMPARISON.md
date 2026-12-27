# How we ran the ChatGPT comparison

We tested two private photos of embossed Braille. The ChatGPT results are from December 20, 2026 (GPT-6.2, extra-high reasoning). We asked ChatGPT to read the photos without web search because a transcription might be available online. We cannot rule out prior exposure in training.

## Offline browser timings, December 27, 2026

We ran Debrailler v4 ([Site `203695a`](https://github.com/debrailler/debrailler-site/commit/203695aa2bee8923797a9789065150c6b278a526)) in headless Chromium 149.0.7827.55 on Linux with an NVIDIA RTX 5080. The reader selected WebGPU with JSPI, FP32 and graph capture. For each page we installed the Document reader in a fresh profile, stopped the local server and restarted Chromium offline. We observed no external requests, including from workers.

We timed each click on **Translate page** to the first animation frame with visible print text. Each trial imported the original photo again in single-sided mode. The first scan followed the offline restart. For the five warm trials we waited for the reader to finish preparing the GPU during photo review. For five more trials we clicked immediately after checking the outline. The site reports the warm medians.

| Time in milliseconds | Russian | English |
| --- | ---: | ---: |
| First scan | 1496.98 | 1515.63 |
| Warm trials | 947.95, 915.04, 914.19, 914.94, 934.28 | 864.64, 881.21, 864.97, 931.60, 914.76 |
| Warm median (range) | 915.04 (914.19–947.95) | 881.21 (864.64–931.60) |
| Immediate median (range) | 1514.98 (1481.25–1531.61) | 1530.24 (1514.69–1581.12) |
| GPU preparation during review, warm median | 682.43 | 672.43 |
| File selection to visible text, warm median | 1827.91 | 1725.08 |

The Russian original matched the earlier preview (sampled RGB correlation 0.997). The English JPEG matched the saved download byte for byte. We reconstructed print references from the annotated Braille with the reader’s Russian and uncontracted English Liblouis tables, trimming line edges and preserving line breaks. All 11 reads per page reproduced the documented reference lengths and edit counts. The earlier comparison recorded no photo or reference hashes, so we cannot verify historical byte identity. The private photos and transcripts are unavailable for independent replay.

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

## English page with a clipped corner

The 3072 × 4080 photo shows a 23-line hand-embossed page (644 Braille characters including line breaks, 624 print characters). One corner was clipped. We read the full photo without rectification, using 22 tiles.

| Run | Print result | Time |
| --- | --- | --- |
| Debrailler offline in browser | 4 / 624 edits (99.4%) | 0.881 s warm median |
| ChatGPT with Python cropping and zoom | 1 / 624 edit (99.8%) | 7 min 29 s |
| ChatGPT with vision only | 127 / 624 edits (79.6%) after Liblouis back-translation | 13 min 44 s |

The vision-only prompt requested Braille cells, not print text. We back-translated those cells with the same Liblouis table to score all three runs against the print reference. The tool-assisted run's one print edit was a standalone ⠦ rendered as a question mark rather than an opening quotation mark.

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

## Earlier measurements, December 20, 2026

Both earlier runs used 24 tiles. On the Russian page the native iPhone 15 Pro Release build took about 0.75 s from tap to text with automatic corner detection and rectification, including 0.47 s for recognition and translation. The unrectified English page took 0.6 s on a desktop GPU and 5.3 s with four CPU threads in ONNX. We did not time the English page on an iPhone.

## Reading the numbers

Print accuracy is one minus character edit distance divided by the print reference length. We count an empty answer as a failed read. These examples cannot establish overall accuracy or isolate inference speed. In particular, the English vision-only run requested a different output format from the tool-assisted run, so that pair does not isolate the effect of tools.
