// Feed the upstream reader exactly one already-oriented RGB image on stdin.
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { pathToFileURL } from 'node:url';

const [js, models, w, h] = process.argv.slice(2);
const reader = await import(pathToFileURL(join(js, 'src/index.js')));
const detector = await reader.CellDetector.load(readFileSync(join(models, 'cell_detector.onnx')));
const classifier = await reader.CellClassifier.load(readFileSync(join(models, 'cell_classifier.onnx')));
const width = Number(w);
const height = Number(h);
const rgb = Float32Array.from(readFileSync(0));
if (rgb.length !== width * height * 3) throw new Error('Incomplete RGB input');
const { cells } = await reader.readPage(detector, classifier, { rgb, width, height });
process.stdout.write(reader.layoutToUnicodeBraille(reader.layoutCellsIntoLines(cells)));
