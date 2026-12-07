import torch
from PIL import Image
from torchvision import transforms
from models import build_model

def predict_image(image, model_name="mobilenet_v2"):
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt=torch.load(f"models/{model_name}_best.pth",map_location=device)
    size=ckpt.get("img_size",224); classes=ckpt["classes"]
    model=build_model(model_name,len(classes),pretrained=False).to(device)
    model.load_state_dict(ckpt["state_dict"]); model.eval()
    tf=transforms.Compose([transforms.Resize((size,size)),transforms.ToTensor(),transforms.Normalize([.485,.456,.406],[.229,.224,.225])])
    if not isinstance(image,Image.Image): image=Image.open(image).convert("RGB")
    x=tf(image.convert("RGB")).unsqueeze(0).to(device)
    with torch.no_grad(): probs=torch.softmax(model(x),dim=1)[0]
    idx=int(probs.argmax())
    return classes[idx], float(probs[idx]), {classes[i]:float(probs[i]) for i in range(len(classes))}