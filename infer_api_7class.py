import torch
import numpy as np
from torchvision import transforms
from PIL import Image
from sketch_recognition import SketchRecModel

CATEGORIES = ["airplane", "bus", "cat", "fish", "cake", "butterfly", "umbrella"]
CAT2ID = {cat: idx for idx, cat in enumerate(CATEGORIES)}
ID2CAT = {idx: cat for idx, cat in enumerate(CATEGORIES)}

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_PATH = "sketch_rec_best.pth"
IMG_SIZE = 224
transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485], std=[0.229])
])

model = SketchRecModel(num_classes=len(CATEGORIES)).to(DEVICE)
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE, weights_only=True), strict=True)
model.eval()
print(f"7 class sketch recognition api loaded | device: {DEVICE} | model: {MODEL_PATH}")

def infer_sketch_from_file(sketch_img_path):
    try:
        img = Image.open(sketch_img_path).convert('L')
        img_tensor = transform(img).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            output = model(img_tensor)
            pred_id = torch.argmax(output, dim=1).item()
            pred_cat = ID2CAT[pred_id]
            confidence = torch.softmax(output, dim=1)[0][pred_id].item()
        return pred_cat, pred_id, round(confidence, 4)
    except Exception as e:
        print(f"predict failed: {str(e)}")
        return None, None, 0.0

def infer_sketch_from_tensor(sketch_tensor):
    try:
        sketch_tensor = sketch_tensor.to(DEVICE)
        with torch.no_grad():
            output = model(sketch_tensor)
            pred_ids = torch.argmax(output, dim=1).cpu().numpy()
            confidences = torch.softmax(output, dim=1).cpu().numpy()
            pred_cats = [ID2CAT[idx] for idx in pred_ids]
            confs = [round(confidences[i][idx],4) for i,idx in enumerate(pred_ids)]
        if len(pred_cats) == 1:
            return pred_cats[0], pred_ids[0], confs[0]
        return pred_cats, pred_ids.tolist(), confs
    except Exception as e:
        print(f"tensor predict failed: {str(e)}")
        return None, None, 0.0

def check_gen_sketch_correct(gen_sketch_tensor, target_cat):
    if target_cat not in CAT2ID:
        print(f"target cat error | valid cats: {CATEGORIES}")
        return False, None, 0.0
    pred_cat, _, confidence = infer_sketch_from_tensor(gen_sketch_tensor)
    is_correct = (pred_cat == target_cat)
    return is_correct, pred_cat, confidence

if __name__ == "__main__":
    test_sketch_path = "test_sketch.png"
    try:
        pred_cat, pred_id, conf = infer_sketch_from_file(test_sketch_path)
        print(f"\nfile predict | path: {test_sketch_path}")
        print(f"pred cat: {pred_cat} | id: {pred_id} | conf: {conf}")
    except:
        print(f"\ntest file skip | {test_sketch_path} not found")
    
    mock_gen_tensor = torch.randn(1,1,224,224)
    target_category = "cat"
    is_correct, pred_cat, conf = check_gen_sketch_correct(mock_gen_tensor, target_category)
    print(f"\ntensor predict + check")
    print(f"target: {target_category} | pred: {pred_cat} | correct: {is_correct} | conf: {conf}")