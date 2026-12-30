"""Speaks the lines of the video with a free computer voice (LJSpeech, public domain, with the Apache-2.0 models of TensorFlowTTS).
python video/voice.py <folder with fastspeech2_quant.tflite and mbmelgan.tflite> <output folder>
The two models are in github.com/TensorSpeech/TensorFlowTTS, examples/android/app/src/main/assets. Needs tensorflow and flatbuffers."""
import json, pathlib, re, sys, wave, numpy as np, flatbuffers, tensorflow as tf
from tensorflow.lite.python import schema_py_generated as S
H = pathlib.Path(__file__).parent; SRC, OUT = map(pathlib.Path, sys.argv[1:3]); OUT.mkdir(parents=True, exist_ok=True); RATE = 22050
ARPA = "AA AA0 AA1 AA2 AE AE0 AE1 AE2 AH AH0 AH1 AH2 AO AO0 AO1 AO2 AW AW0 AW1 AW2 AY AY0 AY1 AY2 B CH D DH EH EH0 EH1 EH2 ER ER0 ER1 ER2 EY EY0 EY1 EY2 F G HH IH IH0 IH1 IH2 IY IY0 IY1 IY2 JH K L M N NG OW OW0 OW1 OW2 OY OY0 OY1 OY2 P R S SH T TH UH UH0 UH1 UH2 UW UW0 UW1 UW2 V W Y Z ZH".split()
ID = {s: i for i, s in enumerate(["pad", "-", *"!'(),.:;? ", *"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz", *["@"+a for a in ARPA], "eos"])}
def words_model():
    """The phone file asks for one TensorFlow-only step (random numbers). TFLite has the same step built in, so swap it."""
    m = S.ModelT.InitFromObj(S.Model.GetRootAsModel((SRC/"fastspeech2_quant.tflite").read_bytes(), 0)); k = next(i for i, c in enumerate(m.operatorCodes) if c.customCode and b"FlexRandomUniform" in c.customCode); c = m.operatorCodes[k]; c.customCode, c.builtinCode, c.deprecatedBuiltinCode, c.version = None, S.BuiltinOperator.RANDOM_UNIFORM, 127, 1
    for o in (o for g in m.subgraphs for o in g.operators if o.opcodeIndex == k): o.customOptions, o.builtinOptionsType, o.builtinOptions = None, S.BuiltinOptions.RandomOptions, S.RandomOptionsT(); o.builtinOptions.seed, o.builtinOptions.seed2 = 1, 2
    f = flatbuffers.Builder(1024); f.Finish(m.Pack(f), b"TFL3"); return tf.lite.Interpreter(model_content=bytes(f.Output()))
A, B = words_model(), tf.lite.Interpreter(str(SRC/"mbmelgan.tflite"))
def ids(text):
    """Lower-case letters. A word in {curly brackets} is given by its sounds."""
    out = []
    for part in re.split(r"(\{[^}]+\})", text): out += [ID["@"+a] for a in part[1:-1].split()] if part.startswith("{") else [ID[c] for c in part.lower() if c in ID]
    return out+[ID["eos"]]
def say(text, speed=1.):
    x = np.array([ids(text)], np.int32); d = A.get_input_details(); [A.resize_tensor_input(d[i]["index"], x.shape) for i in (0, 1)]; A.allocate_tensors()
    for k, v in zip(d, (x, np.ones_like(x), *(np.array([v], t) for v, t in ((0, np.int32), (speed, np.float32), (1, np.float32), (1, np.float32))))): A.set_tensor(k["index"], v)
    A.invoke(); m = A.get_tensor(A.get_output_details()[1]["index"]); e = B.get_input_details()[0]["index"]; B.resize_tensor_input(e, m.shape); B.allocate_tensors(); B.set_tensor(e, m); B.invoke(); y = B.get_tensor(B.get_output_details()[0]["index"])[0, :, 0]
    loud = np.where(np.abs(y) > .004*np.abs(y).max())[0]; return y[max(0, loud[0]-1500):loud[-1]+1800]
SOUND = json.loads((H/"sounds.json").read_text()) if (H/"sounds.json").exists() else {}; long = {}
for k, line in json.loads((H/"lines.json").read_text()).items():
    y = []
    for s in re.split(r"(?<=[.?!])\s+", line):
        for w, a in SOUND.items(): s = re.sub(rf"\b{re.escape(w)}\b", lambda m: a, s, flags=re.I)
        y += [say(s, .97), np.zeros(int(.32*RATE), np.float32)]
    y = np.concatenate(y[:-1]); y = y/np.abs(y).max()*.8; long[k] = round(len(y)/RATE, 2)
    with wave.open(str(OUT/f"{k}.wav"), "wb") as w: w.setnchannels(1); w.setsampwidth(2); w.setframerate(RATE); w.writeframes((y*32767).astype(np.int16).tobytes())
(OUT/"long.json").write_text(json.dumps(long)); print(long, "total", round(sum(long.values()), 1), "s")
