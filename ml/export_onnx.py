"""Turn the trained network into one small file the web page can run."""
import sys, os, torch, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from petcut import PetCut, MEAN, STD
class Web(torch.nn.Module):
    def __init__(s, n): super().__init__(); s.n = n; s.register_buffer("m", torch.tensor(MEAN).view(1, 3, 1, 1)); s.register_buffer("d", torch.tensor(STD).view(1, 3, 1, 1))
    def forward(s, photo): m, k, b, g = s.n((photo-s.m)/s.d, True); return torch.sigmoid(m), torch.softmax(k, 1), b, g
def main(ck, out):
    import onnxruntime as ort
    c = torch.load(ck, map_location="cpu", weights_only=True); n = PetCut(c["width"], tuple(c["dec"])); n.load_state_dict(c["sd"]); w = Web(n).eval(); x = torch.rand(1, 3, 256, 256)
    torch.onnx.export(w, (x,), out, input_names=["photo"], output_names=["mask", "kind", "head", "feat"], opset_version=17, dynamo=False)
    r = ort.InferenceSession(out).run(None, {"photo": x.numpy()}); d = [float(np.abs(a-b.detach().numpy()).max()) for a, b in zip(r, w(x))]
    print("file", os.path.getsize(out)//1024, "KB, biggest difference from the original:", max(d)); assert max(d) < 1e-3
if __name__ == "__main__": main(sys.argv[1], sys.argv[2])
