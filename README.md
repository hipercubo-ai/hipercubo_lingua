# hipercubo_lingua

> **Preview.** An early version of the idea: the code, the numbers and the API may still change.

Language detection with a single
[Hipercubo](https://github.com/hipercubo-ai/hipercubo) neuron: the first
application of the idea.

An 8D hypercube has 256 cells and 16 faces: one face per language. Each piece
of the text (character 2- to 4-grams and the whole word) learns where to
deposit energy, and the cells learn where to route it. The language is the
face through which the most energy leaves.

On snippets of only 20 characters, choosing among 16 languages (chance would
be 6.25%), the neuron is right **96.0%** of the time on the test set, with no
layer after it.

![Each language gets a corner of the hypercube](docs/3-languages.svg)

What it learns is readable: each language takes a corner of the hypercube,
similar languages end up as neighbours (Russian and Bulgarian, Portuguese and
Spanish), and the strongest pieces are the ones a person would point at
(`ão`, `ñ`, `und`, `ъ`).

## A one-file library

```html
<script src="lib/hipercubo_lingua.js"></script>
<script>
  HipercuboLingua.detect("o gato subiu no telhado")
  // → { language: "pt", name: "Portuguese", confidence: 0.99, all: [...] }
</script>
```

It also works with `require` in Node. The file carries the whole model: the
table of pieces at 3 bits per number and the trip through the hypercube
already compiled into a 256 cells × 16 languages matrix. It depends on no
library and no runtime: it is crc32, a few exponentials and a sum.

`lib/example.html` shows the library next to the MediaPipe Language Detector,
on the same text.

## Small enough for the client

The hypercube itself is 4,096 numbers. Almost all of the size is the table of
pieces (200k buckets × 10 numbers), which holds up at few bits per number
without retraining (one scale per column):

| precision | table | accuracy (20 characters) |
|---|---|---|
| float32 | 8.0 MB | 96.00% |
| int8 | 2.0 MB | 95.99% |
| int6 | 1.5 MB | 95.96% |
| int4 | 1.0 MB | 95.97% |
| int3 | 0.75 MB | 95.50% |
| int2 | 0.5 MB | 75.69% |

`lib/hipercubo_lingua.js` (int3) is 1.03 MB, 440 KB gzipped.

## The cost does not grow with the text

The trip through the hypercube happens only once, on the energy already summed
over all pieces. Whether the text has 20 or 20,000 characters, the neuron
routes the same 256 cells. Only the sum of the blobs grows with the text, and
longer texts carry more clues, so the answer gets better while the cost of the
neuron stays the same.

## Run

The trained model, `model-16.pt` (7.7 MB, 96.0% on the test set), is in the
repository, so `predict` works right after cloning:

```bash
pip install torch numpy
python3 language.py predict "the cat climbed onto the roof"
```

To train it again, download `train.csv`, `valid.csv` and `test.csv` from
[papluca/language-identification](https://huggingface.co/datasets/papluca/language-identification)
into `data/` and:

```bash
python3 language.py train                          # ~3 min on CPU → model-16.pt
python3 language.py predict "the cat climbed onto the roof"
python3 language.py export                         # builds lib/hipercubo_lingua.js
```

`hipercubo.py` is the neuron, the same one as in the
[hipercubo](https://github.com/hipercubo-ai/hipercubo) repository.
