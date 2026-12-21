# How we ran the ChatGPT comparison

These are two examples of reading embossed Braille from a photograph, not a population benchmark. We compared Debrailler v4 with ChatGPT (GPT-6.2, extra-high reasoning) on December 20, 2026. Each example uses one source photo and one print reference. The photos and reference transcripts are private, so these exact runs cannot be independently replayed.

We asked ChatGPT not to use web search because a page or its transcription could be available in public data. The goal was to read the photo, not look up the answer. That does not establish that the pages were absent from training data.

## Russian: full page

The 4284 × 5712 photograph shows all four corners of a 27-line page (687 Braille cells, 800 print characters). Debrailler used its Release build on an iPhone 15 Pro with automatic corner detection and rectification, without manual adjustment. The recorded time was about 0.75 s from tap to text; recognition and translation took 0.47 s internally across 24 tiles.

| Run | Print result | Time |
| --- | --- | --- |
| Debrailler on iPhone 15 Pro | 0 / 800 edits (100%) | ~0.75 s tap to text |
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

## English: page with a clipped corner

The 3072 × 4080 photograph shows a 23-line hand-embossed page (644 Braille cells, 624 print characters). Debrailler ran without rectifying the photo and used 24 tiles. The measured time was 0.6 s on a desktop GPU; a four-thread CPU ONNX run took 5.3 s. We expect comparable speed on an iPhone 15 Pro: the separate Russian example took about 0.75 s end to end on that phone, also with 24 tiles. We did not time this English page on the phone.

| Run | Print result | Time |
| --- | --- | --- |
| Debrailler, unrectified | 4 / 624 edits (99.4%) | 0.6 s desktop GPU |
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

## Reading the numbers

Print accuracy is one minus character edit distance divided by the print reference length. An empty answer is a no-read, not an omitted run. The times describe the recorded runs, not a controlled comparison of model inference speeds. In particular, the English vision-only run requested a different output format from the tool-assisted run, so that pair does not isolate the effect of tools.
