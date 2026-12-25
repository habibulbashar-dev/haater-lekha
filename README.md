# Haater Lekha হাতের লেখা

**Write a letter by hand in seven languages. A small neural network reads it in your browser and shows how it decided.**

[**Open Haater Lekha**](https://habibulbashar-dev.github.io/haater-lekha/)

![A Bangla letter written on a slate, with the network's five best guesses beside it](docs/preview.png)

Nothing you write leaves your device. The page has no server and uses no machine learning library: the networks run in under 100 lines of plain JavaScript.

## Languages

| Language | What it reads |
|---|---|
| Bangla | 50 letters and 10 digits |
| English, Malay | 26 letters and 10 digits |
| French | The same, with à â ç é è ê ë î ï ô ù û ü ÿ œ æ |
| Spanish | The same, with á é í ó ú ü ñ |
| Hindi | 12 vowels, 36 consonants and 10 digits |
| Mandarin | 300 common characters, simplified |

Capital and small letters count as one letter. The languages written with Latin letters share one network.

## What you can do

- Write with a finger, a pen or a mouse, and see the five best guesses change after every stroke.
- See what all 168 filters found in your writing, and enlarge any of them.
- Find out **which ink mattered**. The page covers the writing piece by piece and measures how much each piece helped the answer.
- Practise: the page asks for a sign and tells you how clearly you wrote it.
- Look at real handwriting that the network never learned from.

## How well it reads

"Page's pen" means that the test pictures were redrawn with one even line, like the slate on the page.

| Test | Pictures | Right | Right in first three |
|---|---|---|---|
| **Bangla**, new writers | 11,833 | **95.3%** | 99.0% |
| Bangla, new writers, page's pen | 11,833 | **93.4%** | 98.6% |
| Bangla, bHCR (another team) | 6,000 | **97.4%** | 99.7% |
| Bangla, CMATERdb letters (a third team) | 15,000 | **97.0%** | 99.4% |
| **English and Malay** letters, page's pen | 4,617 | **94.5%** | 99.4% |
| English and Malay letters, EMNIST | 10,400 | **93.6%** | 99.5% |
| Digits 0 to 9, page's pen, digits only | 1,032 | **99.4%** | 100% |
| **French** letters with marks, page's pen\* | 2,400 | **95.5%** | 99.2% |
| **Spanish** letters with marks, page's pen\* | 1,050 | **95.8%** | 98.6% |
| **Hindi** consonants and digits, page's pen | 13,800 | **98.0%** | 99.8% |
| Hindi vowels, page's pen | 178 | **98.3%** | 100% |
| Hindi, second collection, page's pen | 675 | **96.4%** | 99.3% |
| **Mandarin**, 208 characters, page's pen | 1,029 | **95.1%** | 98.8% |
| Mandarin, other collections | 229 | **98.7%** | 100% |

\* These letters were joined by a program from real handwritten letters and real handwritten marks. No open collection of whole handwritten é, ñ or ç could be used, so this is not a test on real ones.

For Bangla, all pictures from one form stay in one part of the data, so the test measures new handwriting. For the other languages the writers are not recorded for every picture, so some test pictures may come from a person whose other pictures were used for learning. All intervals are in `results.json`.

## Things found on the way

**The copy of the Bangla dataset had wrong labels.** 34,905 pictures repeat the name of another picture but show something else, so they were removed. In 14 forms the letters are shifted against their labels. They are listed in `train/shifted_forms.txt` and left out.

**A screen pen is not a paper pen.** The first Bangla model scored about 90% when the test pictures were redrawn with one even line. More learning, with half of the pictures redrawn that way, raised this to 93.4%. The other networks learned from both kinds from the start.

**Characters without handwriting are harder.** For 92 of the 300 Chinese characters, such as 这, 们 and 说, no open handwriting was found. The network learned them from stroke drawings, shaken to look like quick writing. To see what this costs, 42 characters *with* real handwriting were hidden in a separate training and learned from drawings only. Real writing of those 42 was then read correctly 79% of the time, against 94% for the others.

## Limits

- One sign at a time. No words, joined letters or vowel signs.
- O and 0 look the same, and so do I, l and 1. Choose "Letters only" or "Digits only" to help.
- It always picks one of the signs it knows, even for a scribble.
- It was tested on collected handwriting, not on people writing on this page.

## The networks

Six 3×3 convolutions in three groups (24, 48 and 96 filters), then a layer of 128 and one output for each sign: 366,000 to 397,000 weights. They are stored as 8-bit numbers. Each language file is about 600 KB and is fetched only when it is chosen.

`tests/net.test.js` runs 392 pictures through the JavaScript version. All answers are the same as in PyTorch.

## Run it

Open `docs/index.html` in a browser. There is nothing to install.

```bash
node tests/net.test.js            # check the JavaScript network
```

To train again, get the data (see the top of `train/data.py` and `train/more.py`), put it in `data/`, then:

```bash
pip install -r requirements.txt
cd train

# Bangla
python data.py set.npz ext.npz
python train.py 14 set.npz
python pen.py set.npz pen.npz
python train.py 6 set.npz pen.npz
python evaluate.py set.npz ext.npz pen.npz

# latin (7 rounds), hindi (7) or chinese (13)
python more.py latin latin.npz latin-pen.npz
python train.py 7 latin.npz latin-pen.npz latin
python evaluate_more.py latin latin.npz latin-pen.npz
```

## Data and credits

| Data | Used for | Terms |
|---|---|---|
| [BanglaLekha-Isolated](https://data.mendeley.com/datasets/hf6sf8zrkc/2), Biswas and others | Bangla | CC BY 4.0 |
| [bHCR test set](https://github.com/azizHakim/bHCR) | Bangla test only | Apache 2.0 |
| CMATERdb, Jadavpur University (Das et al., 2012) | Bangla test only | Free for non-commercial use |
| [Characters drawn from UNIPEN](https://github.com/sueiras/handwritting_characters_database), Sueiras and others | Latin letters | GPL 3 |
| [EMNIST](https://www.nist.gov/itl/products-and-services/emnist-dataset), Cohen and others (2017) | Latin letters and digits | From NIST Special Database 19 |
| [Devanagari Handwritten Character Dataset](https://archive.ics.uci.edu/dataset/389/devanagari+handwritten+character+dataset), Acharya and Gyawali (2015) | Hindi | CC BY 4.0 |
| A smaller set with vowels, copied in [Devanagari-OCR](https://github.com/aryanjsawant/Devanagari-OCR), which names [MHCD_GIETV1](https://data.mendeley.com/datasets/bxswfmx28z/1) as its source | Hindi | CC BY 4.0 (MHCD_GIETV1) |
| [Traditional Chinese Handwriting Dataset](https://github.com/AI-FREE-Team/Traditional-Chinese-Handwriting-Dataset), AI.FREE Team | Mandarin | CC BY-SA 4.0 |
| [Make Me a Hanzi](https://github.com/skishore/makemeahanzi) | Stroke lines | Arphic Public License |
| [Tegaki and Tomoe](https://github.com/tegaki/tegaki) | Mandarin test only | See the project |

`docs/data/` and `tests/check.json` contain small pictures from BanglaLekha-Isolated, EMNIST, the Devanagari dataset and the Traditional Chinese dataset, resized to 32 × 32. Those pictures keep the terms above.

The code is under the MIT License. Made by [Md Habibul Bashar](https://habibulbashar-dev.github.io/).
