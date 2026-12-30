"""Puts the files from the Kaggle run into the page.
python ml/take_results.py stick-with-me-models.zip [vote-pack.zip]
Only known names are taken from the zips. web/vote is never committed, because it holds contest photos."""
import json, pathlib, re, sys, zipfile
WEB = pathlib.Path(__file__).resolve().parent.parent/"web"

def take(path, to, ok, limit):
    with zipfile.ZipFile(path) as z:
        names = [i for i in z.infolist() if not i.is_dir()]
        odd = [i.filename for i in names if not re.fullmatch(ok, i.filename)]
        assert not odd, f"unexpected files in {path}: {odd[:5]}"
        assert sum(i.file_size for i in names) < limit, "too big"
        to.mkdir(parents=True, exist_ok=True)
        for i in names: (to/i.filename).write_bytes(z.read(i))
    return [i.filename for i in names]

got = take(sys.argv[1], WEB/"models", r"(petcut\.onnx|check\.json|limits\.json|picker\.json|metrics\.json|[a-z_]+\.json)", 60e6)
print("models:", sorted(got))
m = WEB/"models"/"metrics.json"
if m.exists():
    to = WEB.parent/"docs"/"metrics.json"
    # Python writes NaN for "not measured", which is not valid JSON, so it becomes null.
    new = json.loads(m.read_text(), parse_constant=lambda _: None)
    to.write_text(json.dumps(new, indent=2)+"\n"); m.unlink()
    print(json.dumps(new, indent=1)[:6000])
if len(sys.argv) > 2:
    got = take(sys.argv[2], WEB/"vote", r"(pairs\.json|key\.json|\d+[ab]\.webp)", 200e6)
    print("vote files:", len(got))
