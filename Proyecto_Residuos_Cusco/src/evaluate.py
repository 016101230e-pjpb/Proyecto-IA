import argparse, json
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import matplotlib.pyplot as plt
import pandas as pd
from models import build_model

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--model",choices=["baseline","mobilenet_v2","resnet18"],default="mobilenet_v2")
    a=ap.parse_args(); device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt=torch.load(f"models/{a.model}_best.pth",map_location=device)
    size=ckpt.get("img_size",224); classes=ckpt["classes"]
    tf=transforms.Compose([transforms.Resize((size,size)),transforms.ToTensor(),transforms.Normalize([.485,.456,.406],[.229,.224,.225])])
    ds=datasets.ImageFolder("dataset/processed/test",transform=tf)
    if ds.classes != classes: raise SystemExit("Las clases del test no coinciden con las del modelo.")
    dl=DataLoader(ds,batch_size=16,shuffle=False,num_workers=0)
    model=build_model(a.model,len(classes),pretrained=False).to(device); model.load_state_dict(ckpt["state_dict"]); model.eval()
    ys=[]; ps=[]
    with torch.no_grad():
        for x,y in dl:
            p=model(x.to(device)).argmax(1).cpu().tolist(); ys += y.tolist(); ps += p
    report=classification_report(ys,ps,target_names=classes,output_dict=True,zero_division=0)
    acc=accuracy_score(ys,ps); cm=confusion_matrix(ys,ps)
    Path("reports/metrics").mkdir(parents=True,exist_ok=True); Path("reports/figures").mkdir(parents=True,exist_ok=True)
    with open(f"reports/metrics/{a.model}_test_report.json","w") as f: json.dump({"accuracy":acc,"report":report,"confusion_matrix":cm.tolist(),"classes":classes},f,indent=2)
    pd.DataFrame(cm,index=classes,columns=classes).to_csv(f"reports/metrics/{a.model}_confusion_matrix.csv")
    plt.figure(figsize=(10,8)); plt.imshow(cm); plt.title(f"Matriz de confusión - {a.model}"); plt.xlabel("Predicción"); plt.ylabel("Clase real"); plt.xticks(range(len(classes)),classes,rotation=45,ha="right"); plt.yticks(range(len(classes)),classes); plt.colorbar(); plt.tight_layout(); plt.savefig(f"reports/figures/{a.model}_confusion_matrix.png",dpi=160); plt.close()
    print("Accuracy test:",round(acc,4)); print(classification_report(ys,ps,target_names=classes,zero_division=0))
if __name__=="__main__": main()