from pathlib import Path
import base64, io, os, csv

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet18
from torchvision import transforms
from PIL import Image
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = Path(__file__).resolve().parent / 'best_resnet18.pth'
FRONTEND = ROOT / 'frontend'
REPORTS = ROOT / 'reports'
# Default matches the user's current project layout:
# BUSI_AI_Project/data/BUSI/{benign,malignant,normal}
DATA_DIR = Path(os.environ.get('BUSI_DATA_DIR', Path(__file__).resolve().parents[2] / 'data' / 'BUSI'))
CLASSES = ['benign', 'malignant', 'normal']
CLASS_ZH = {'benign': '良性', 'malignant': '惡性', 'normal': '正常'}
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

app = FastAPI(title='BUSI Research Assistant', version='0.7.0', description='Research prototype for BUSI ultrasound classification, Grad-CAM and lesion-mask comparison.')
app.mount('/static', StaticFiles(directory=FRONTEND), name='static')
model = None


def load_model():
    global model
    if model is not None:
        return model
    if not MODEL_PATH.exists():
        raise RuntimeError(f'Model checkpoint not found: {MODEL_PATH}')
    net = resnet18(weights=None)
    net.fc = nn.Linear(net.fc.in_features, 3)
    try:
        ckpt = torch.load(MODEL_PATH, map_location='cpu', weights_only=False)
    except TypeError:
        ckpt = torch.load(MODEL_PATH, map_location='cpu')
    state = ckpt.get('model_state_dict', ckpt)
    net.load_state_dict(state)
    net.eval().to(DEVICE)
    model = net
    return model


transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
])


def encode_png(img):
    buf = io.BytesIO()
    img.save(buf, format='PNG')
    return base64.b64encode(buf.getvalue()).decode('ascii')


def screen_ultrasound(image: Image.Image):
    """Conservative image-statistics gate for obvious non-ultrasound inputs.

    This is NOT a trained modality/OOD classifier and cannot prove an image is
    breast ultrasound. It only blocks obvious colour/low-texture/non-image-like
    inputs while allowing BUSI-like grayscale sonograms through.
    """
    rgb = image.convert('RGB')
    w, h = rgb.size
    if min(w, h) < 96:
        return False, '影像尺寸過小，無法可靠分析。請上傳清晰的乳房超音波原始影像。', {}
    arr = np.asarray(rgb.resize((224, 224)), dtype=np.float32) / 255.0
    gray = arr.mean(axis=2)
    saturation = arr.max(axis=2) - arr.min(axis=2)
    grayscale_ratio = float(np.mean(saturation < 0.08))
    hist, _ = np.histogram(gray, bins=32, range=(0, 1), density=False)
    p = hist.astype(np.float64) / max(hist.sum(), 1)
    p = p[p > 0]
    entropy = float(-(p * np.log2(p)).sum())
    patch_stds = [gray[y:y+28, x:x+28].std() for y in range(0, 224, 28) for x in range(0, 224, 28)]
    texture = float(np.mean(patch_stds))
    stats = {'grayscale_ratio': grayscale_ratio, 'entropy': entropy, 'texture_score': texture}

    # BUSI reference examples are grayscale and have visible speckle/tissue texture.
    # Thresholds intentionally target obvious out-of-domain inputs, not subtle cases.
    if grayscale_ratio < 0.72:
        return False, '影像含有大量彩色資訊，與本系統預期的 BUSI 灰階乳房超音波影像不符。請確認上傳的是原始超音波影像，而非一般照片或其他影像。', stats
    if entropy < 3.0 or texture < 0.025:
        return False, '影像紋理或灰階分布不像可分析的超音波影像，系統已停止分類。請上傳清晰的 BUSI 乳房超音波原始影像。', stats
    return True, '通過初步影像格式檢查。此檢查不能保證影像一定是乳房超音波，請確認來源。', stats


def gradcam(net, tensor, class_idx):
    activations, gradients = {}, {}
    target_layer = net.layer4[-1].conv2
    def forward_hook(_m, _i, output):
        activations['value'] = output
        output.register_hook(lambda grad: gradients.__setitem__('value', grad))
    handle = target_layer.register_forward_hook(forward_hook)
    net.zero_grad(set_to_none=True)
    logits = net(tensor)
    logits[0, class_idx].backward()
    handle.remove()
    acts = activations['value'].detach()
    grads = gradients['value'].detach()
    weights = grads.mean(dim=(2, 3), keepdim=True)
    cam = torch.relu((weights * acts).sum(dim=1, keepdim=True))
    cam = F.interpolate(cam, size=(224, 224), mode='bilinear', align_corners=False)[0, 0]
    cam = cam.cpu().numpy()
    cam -= cam.min()
    if cam.max() > 0:
        cam /= cam.max()
    return cam


def find_matching_masks(filename):
    """Find BUSI lesion masks for a matching original filename, if available."""
    if not DATA_DIR.exists():
        return []
    stem = Path(filename).stem
    matches = []
    for class_dir in DATA_DIR.iterdir():
        if not class_dir.is_dir():
            continue
        for candidate in class_dir.glob(f'{stem}_mask*.png'):
            matches.append(candidate)
    return sorted(matches)


def lesion_comparison(cam, filename):
    masks = find_matching_masks(filename)
    if not masks:
        return {'available': False, 'message': '找不到與此檔名對應的 BUSI lesion mask。若上傳的是外部影像，請先提供對應遮罩；Normal 影像通常沒有病灶遮罩。'}
    combined = np.zeros((224, 224), dtype=np.uint8)
    for path in masks:
        with Image.open(path) as m:
            m = m.convert('L').resize((224, 224), Image.Resampling.NEAREST)
            combined = np.maximum(combined, (np.asarray(m) > 0).astype(np.uint8))
    lesion = combined > 0
    if not lesion.any():
        return {'available': False, 'message': '對應遮罩為空，無法計算病灶重疊。'}
    # Threshold the top 20% of CAM pixels, matching the exploratory analysis protocol.
    threshold = float(np.quantile(cam, 0.80))
    attention = cam >= threshold
    intersection = int(np.logical_and(attention, lesion).sum())
    dice = float(2 * intersection / max(int(attention.sum() + lesion.sum()), 1))
    recall = float(intersection / max(int(lesion.sum()), 1))
    attention_mass = float(cam[lesion].sum() / max(float(cam.sum()), 1e-12))
    return {
        'available': True,
        'mask_count': len(masks),
        'dice_top20': dice,
        'lesion_recall_top20': recall,
        'attention_mass_in_lesion': attention_mass,
        'threshold_definition': 'Grad-CAM 最高 20% 像素與 BUSI lesion mask 比較',
        'message': '此比較衡量模型注意力與人工病灶遮罩的空間重疊，不代表病灶分割準確率或因果解釋。'
    }


@app.get('/')
def home():
    return FileResponse(FRONTEND / 'index.html')


@app.get('/research')
def research_page():
    return FileResponse(FRONTEND / 'research.html')


@app.get('/api/health')
def health():
    try:
        load_model()
        return {'status': 'ok', 'device': str(DEVICE), 'model': 'ResNet18', 'classes': CLASSES, 'version': '0.7.0'}
    except Exception as e:
        raise HTTPException(status_code=503, detail=str(e))



def read_report_csv(filename):
    path = REPORTS / filename
    if not path.exists():
        return []
    with path.open('r', encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


@app.get('/api/research-summary')
def research_summary():
    """Return research aggregates from the CSV files."""

    def safe_float(value, default=0.0):
        try:
            return float(value)
        except (TypeError, ValueError):
            return default

    def safe_int(value, default=0):
        try:
            return int(float(value))
        except (TypeError, ValueError):
            return default

    # 1. Test set metrics
    test_rows = read_report_csv('test_set_summary.csv')
    metrics = {}

    for row in test_rows:
        metric_name = row.get('metric', '').strip()

        if not metric_name:
            continue

        metrics[metric_name] = {
            'value': safe_float(row.get('value')),
            'sample_size': safe_int(row.get('sample_size')),
            'note': row.get('note', '')
        }

    # 2. Grad-CAM correctness analysis
    gradcam_rows = read_report_csv(
        'gradcam_correctness_summary.csv'
    )

    gradcam = {
        'groups': [],
        'p_values': {}
    }

    p_value_mapping = {
        'Mann-Whitney_U_p_dice': 'dice',
        'Mann-Whitney_U_p_lesion_recall': 'lesion_recall',
        'Mann-Whitney_U_p_attention_mass': 'attention_mass'
    }

    for row in gradcam_rows:
        group = row.get('group', '').strip()

        if group in ('correct', 'incorrect'):
            gradcam['groups'].append({
                'group': group,
                'n': safe_int(row.get('n')),
                'top20_dice_mean': safe_float(
                    row.get('top20_dice_mean')
                ),
                'lesion_attention_recall_mean': safe_float(
                    row.get('lesion_attention_recall_mean')
                ),
                'note': row.get('note', '')
            })

        elif group in p_value_mapping:
            gradcam['p_values'][
                p_value_mapping[group]
            ] = safe_float(row.get('top20_dice_mean'))

    # 3. Artifact summary
    artifact_rows = read_report_csv('artifact_summary.csv')
    artifacts = []

    for row in artifact_rows:
        artifact = row.get('artifact', '').strip()

        if not artifact:
            continue

        artifacts.append({
            'artifact': artifact,
            'yes': safe_int(row.get('yes')),
            'no': safe_int(row.get('no')),
            'uncertain': safe_int(row.get('uncertain')),
            'note': row.get('note', '')
        })

    # 4. Return research summary
    return {
        'version': '0.7.0',
        'data_source': 'reports/*.csv',

        'test_set': metrics,

        'gradcam': gradcam,

        'artifacts': artifacts,

        'validation': {
            'best_epoch': 19,
            'accuracy': 0.8942,
            'macro_f1': 0.8858
        },

        'caveat': (
            'Research prototype only. '
            'Test set contains 104 images. '
            'Artifact analysis is exploratory and based on '
            '89 manually reviewed images. '
            'Grad-CAM is an approximate visualization, '
            'not a causal explanation or diagnostic result.'
        )
    }
@app.get('/api/research-data-status')
def research_data_status():
    required = ['test_set_summary.csv', 'gradcam_correctness_summary.csv', 'artifact_summary.csv']
    return {
        'source': 'reports/',
        'files': [{'name': name, 'exists': (REPORTS / name).exists()} for name in required],
        'dynamic': True
    }


@app.post('/api/predict')
async def predict(file: UploadFile = File(...)):
    if not file.content_type or not file.content_type.startswith('image/'):
        raise HTTPException(status_code=400, detail='請上傳 PNG、JPG 或 WEBP 影像檔案。')
    raw = await file.read()
    if len(raw) > 12 * 1024 * 1024:
        raise HTTPException(status_code=413, detail='檔案不可超過 12 MB。')
    try:
        image = Image.open(io.BytesIO(raw)).convert('RGB')
    except Exception:
        raise HTTPException(status_code=400, detail='無法讀取影像，請確認檔案格式。')

    accepted, screening_message, screening_stats = screen_ultrasound(image)
    if not accepted:
        raise HTTPException(status_code=422, detail=screening_message)

    net = load_model()
    tensor = transform(image).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        logits = net(tensor)
        probs = torch.softmax(logits, dim=1)[0].cpu().numpy()
    pred_idx = int(np.argmax(probs))
    tensor_cam = tensor.detach().clone().requires_grad_(True)
    cam = gradcam(net, tensor_cam, pred_idx)
    resized = image.resize((224, 224))
    heat = np.zeros((224, 224, 3), dtype=np.uint8)
    heat[..., 0] = np.clip(255 * np.minimum(1, 1.5 * cam), 0, 255).astype(np.uint8)
    heat[..., 1] = np.clip(255 * np.maximum(0, 1 - np.abs(cam - 0.5) * 3), 0, 255).astype(np.uint8)
    heat[..., 2] = np.clip(255 * np.maximum(0, 1 - 2 * cam), 0, 255).astype(np.uint8)
    overlay = Image.blend(resized.convert('RGB'), Image.fromarray(heat, 'RGB'), alpha=0.38)
    filename = Path(file.filename or 'uploaded_image').name
    return {
        'filename': filename,
        'prediction': CLASSES[pred_idx],
        'prediction_zh': CLASS_ZH[CLASSES[pred_idx]],
        'confidence': float(probs[pred_idx]),
        'probabilities': {c: float(probs[i]) for i, c in enumerate(CLASSES)},
        'probabilities_zh': {CLASS_ZH[c]: float(probs[i]) for i, c in enumerate(CLASSES)},
        'original_image': encode_png(resized),
        'gradcam_overlay': encode_png(overlay),
        'gradcam_heatmap': encode_png(Image.fromarray(heat, 'RGB')),
        'device': str(DEVICE),
        'model': 'ResNet18',
        'screening': {'passed': True, 'message': screening_message, 'statistics': screening_stats},
        'lesion_comparison': lesion_comparison(cam, filename),
        'notice': '研究用途原型，非醫療診斷。Grad-CAM 僅為模型注意力近似視覺化。'
    }
