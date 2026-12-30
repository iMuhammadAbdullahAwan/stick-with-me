# Stick With Me

Chat stickers made from rescue pets' own photos. An entry for the Kaggle hackathon "PetFinder.my - AI Fur Good". This project is not run by PetFinder.my.

**Try it:** https://imuhammadabdullahawan.github.io/stick-with-me/ (tap "Try with sample photos" if you have no pet photo at hand)

A rescuer adds a few phone photos of one cat or dog. The page cuts the pet out, leaves out blurry and repeated photos, and makes a sticker sheet with English or Malay words. Some stickers can move. Friends take three stickers free and can give money for the full pack.

**Payments in this demo are simulated. No real money moves.**

## How it works

Everything runs in the visitor's browser. Photos are never uploaded.

| Part | File |
|---|---|
| Runs the network, and unpacks its runtime (4 MB in place of 15) | `web/js/cut.worker.js` |
| Finds and cuts out the pet, in two looks | `web/js/cut.js`, `web/models/petcut.onnx` |
| Says if a cut-out is clean enough | `web/models/check.json` |
| Picks the best photos | `web/js/rules.js`, `web/models/like.json`, `web/models/limits.json` |
| Draws the sticker, white edge, words and movement | `web/js/sticker.js` |
| Writes still and moving WebP files | `web/js/webp.js` |
| Supporter page and test payment | `web/pack.html`, `web/js/pack.js`, `web/js/money.js` |
| Friends' vote, with no server | `web/vote.html`, `web/js/vote.js` |

The models are trained and tested in `notebook/stick-with-me.ipynb`. It is built from `ml/` with `python ml/build_notebook.py notebook/stick-with-me.ipynb`.

## Run it

```
node test/serve.mjs web 8080
```

Then open http://127.0.0.1:8080. Any static host works. There is no build step.

## Use new models

1. Run the notebook on Kaggle with Internet and a GPU on.
2. Download `stick-with-me-models.zip` and unzip it into `web/models/`.
3. For the vote, unzip `vote-pack.zip` into `web/vote/`. Do not commit that folder: the photos are PetFinder.my starter data and may not be shared.

## Tests

```
cd test && npm install && npm test
```

The same trip in WebKit, the engine inside Safari (Linux, `apt install webkit2gtk-driver xvfb`): `node test/webkit.mjs`.

## Credits and licences

- Code: MIT.
- Pet outlines for training: Oxford-IIIT Pet (CC BY-SA 4.0), Parkhi, Vedaldi, Zisserman and Jawahar, 2012.
- Photos of other things: Caltech-101 (CC BY 4.0), Li, Andreeto, Ranzato and Perona.
- Starting weights: MobileNetV2 by d-li14 (Apache 2.0).
- In the browser: ONNX Runtime Web (MIT), jSquash WebP (Apache 2.0), Baloo 2 and Figtree fonts (OFL 1.1).
- The example cat (called Milo here), `web/samples/` and `test/files/kitten-*.jpg`: photos Bengal_72, 71, 66 and 70 of the Oxford-IIIT Pet test photos (CC BY-SA 4.0).
- `test/files/chelsea*.jpg`: the cat Chelsea, photo by Stéfan van der Walt (CC0). Used by the tests only.
- `test/files/dog.jpg`: photo leonberger_46 of the Oxford-IIIT Pet test photos (CC BY-SA 4.0). Used by the tests only.
- The voice in the video: FastSpeech2 and Multi-band MelGAN from TensorFlowTTS (Apache 2.0), trained on LJSpeech (public domain). The models are not in this repository.
- PetFinder.my starter data: used for training on Kaggle only. Not in this repository.
