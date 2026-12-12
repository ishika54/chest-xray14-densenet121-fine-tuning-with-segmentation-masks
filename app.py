"""Gradio demo: DenseNet-121 vs mask-guided DenseNet-121 with PSPNet masks and Grad-CAM.
Research demo only, not a diagnostic tool."""
import cv2, numpy as np, torch, torch.nn as nn, torch.nn.functional as F, torchvision
import torchxrayvision as xrv, gradio as gr

LABELS = ["Atelectasis", "Cardiomegaly", "Effusion", "Infiltration", "Mass", "Nodule", "Pneumonia",
          "Pneumothorax", "Consolidation", "Edema", "Emphysema", "Fibrosis", "Pleural_Thickening", "Hernia"]
IMG, BG_KEEP = 224, 0.3
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
AUTO = "Top predicted (mask-guided)"

seg = xrv.baseline_models.chestx_det.PSPNet().eval()
nets = {}
for name, f in [("base", "baseline.pt"), ("guided", "maskguided.pt")]:
    m = torchvision.models.densenet121(weights=None); m.classifier = nn.Linear(1024, len(LABELS))
    m.load_state_dict(torch.load(f, map_location="cpu")); nets[name] = m.eval()

def preprocess(gray):                                   # same as training: resize, percentile clip, CLAHE
    x = cv2.resize(gray, (IMG, IMG), interpolation=cv2.INTER_AREA).astype(np.float32)
    lo, hi = np.percentile(x, (1, 99)); x = np.clip((x - lo) / max(hi - lo, 1e-6), 0, 1) * 255
    return cv2.createCLAHE(2.0, (8, 8)).apply(x.astype(np.uint8))

@torch.no_grad()
def segment(gray):
    x = cv2.resize(gray, (512, 512), interpolation=cv2.INTER_AREA)
    x = (torch.from_numpy(x).float()[None, None] / 255 * 2 - 1) * 1024
    p = torch.sigmoid(seg(x))[0]
    lung, heart = (p[4] > .5) | (p[5] > .5), p[8] > .5          # Left/Right Lung, Heart
    code = lung.to(torch.uint8); code[heart] = 2
    return F.interpolate(code[None, None].float(), size=(IMG, IMG), mode="nearest")[0, 0].byte()

def mask_guided(x, code):                               # x: (1,H,W) in [0,1]
    roi = (code > 0).float()[None, None]
    roi = F.avg_pool2d(F.max_pool2d(roi, 11, 1, 5), 9, 1, 4)
    return x * (BG_KEEP + (1 - BG_KEEP) * roi[0])

def to_input(x): return (x.repeat(3, 1, 1)[None] - MEAN) / STD

def gradcam(model, x, k):
    with torch.enable_grad():
        act = F.relu(model.features(x)); act.retain_grad()
        logit = model.classifier(F.adaptive_avg_pool2d(act, 1).flatten(1))[0, k]
        model.zero_grad(); logit.backward()
        cam = F.relu((act.grad.mean((2, 3), keepdim=True) * act).sum(1, keepdim=True))
        cam = F.interpolate(cam, (IMG, IMG), mode="bilinear", align_corners=False)[0, 0].detach()
    return (cam / (cam.max() + 1e-8)).numpy()

def gray3(img): return np.stack([img] * 3, -1)

def overlay_mask(img, code):
    rgb, c = gray3(img).astype(np.float32), code.numpy()
    rgb[c == 1] = .6 * rgb[c == 1] + .4 * np.array([0, 100, 255]); rgb[c == 2] = .6 * rgb[c == 2] + .4 * np.array([255, 60, 60])
    return rgb.astype(np.uint8)

def overlay_cam(img, cam):
    heat = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)[:, :, ::-1]
    return (.55 * gray3(img) + .45 * heat).astype(np.uint8)

def analyze(image, target):
    if image is None: raise gr.Error("Upload a chest X-ray first.")
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if image.ndim == 3 else image
    img = preprocess(gray); x = torch.from_numpy(img).float()[None] / 255
    code = segment(gray); xg = mask_guided(x, code)
    inp = {"base": to_input(x), "guided": to_input(xg)}
    with torch.no_grad():
        probs = {n: torch.sigmoid(m(inp[n]))[0].numpy() for n, m in nets.items()}
    k = int(np.argmax(probs["guided"])) if target == AUTO else LABELS.index(target)
    cams = {n: overlay_cam(img, gradcam(m, inp[n], k)) for n, m in nets.items()}
    as_label = lambda p: {l: float(v) for l, v in zip(LABELS, p)}
    return (gray3(img), overlay_mask(img, code), (gray3((xg[0].numpy() * 255).astype(np.uint8))),
            as_label(probs["base"]), as_label(probs["guided"]), cams["base"], cams["guided"])

with gr.Blocks(title="Chest X-ray: DenseNet-121 vs mask-guided") as demo:
    gr.Markdown("# Chest X-ray: DenseNet-121 vs mask-guided DenseNet-121\nResearch demo trained on NIH ChestX-ray14. Not for clinical use.")
    with gr.Row():
        inp = gr.Image(type="numpy", label="Frontal chest X-ray (PNG/JPG)")
        with gr.Column():
            target = gr.Dropdown([AUTO] + LABELS, value=AUTO, label="Grad-CAM class")
            btn = gr.Button("Analyze", variant="primary")
    with gr.Row():
        o1, o2, o3 = gr.Image(label="CLAHE input"), gr.Image(label="PSPNet lung (blue) / heart (red)"), gr.Image(label="Mask-guided input")
    with gr.Row():
        l1, l2 = gr.Label(num_top_classes=14, label="DenseNet-121"), gr.Label(num_top_classes=14, label="Mask-guided DenseNet-121")
    with gr.Row():
        c1, c2 = gr.Image(label="Grad-CAM: DenseNet-121"), gr.Image(label="Grad-CAM: mask-guided")
    btn.click(analyze, [inp, target], [o1, o2, o3, l1, l2, c1, c2])

demo.launch()
