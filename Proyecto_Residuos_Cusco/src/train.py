import argparse, json, time, copy
from pathlib import Path
import torch
from torch import nn, optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from models import build_model

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--model",choices=["baseline","mobilenet_v2","resnet18"],default="mobilenet_v2")
    ap.add_argument("--epochs",type=int,default=8)
    ap.add_argument("--batch",type=int,default=16)
    ap.add_argument("--img-size",type=int,default=224)
    args=ap.parse_args()
    torch.manual_seed(42)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    size=args.img_size
    train_tf=transforms.Compose([
        transforms.Resize((size,size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(12),
        transforms.ColorJitter(brightness=.15,contrast=.15,saturation=.12),
        transforms.ToTensor(),
        transforms.Normalize([.485,.456,.406],[.229,.224,.225])
    ])
    eval_tf=transforms.Compose([
        transforms.Resize((size,size)),transforms.ToTensor(),
        transforms.Normalize([.485,.456,.406],[.229,.224,.225])
    ])
    root=Path("dataset/processed")
    train_ds=datasets.ImageFolder(root/"train",transform=train_tf)
    val_ds=datasets.ImageFolder(root/"val",transform=eval_tf)
    if train_ds.classes != val_ds.classes:
        raise SystemExit("Las clases de train y val no coinciden.")
    train_dl=DataLoader(train_ds,batch_size=args.batch,shuffle=True,num_workers=0)
    val_dl=DataLoader(val_ds,batch_size=args.batch,shuffle=False,num_workers=0)
    model=build_model(args.model,len(train_ds.classes),pretrained=(args.model!="baseline")).to(device)
    criterion=nn.CrossEntropyLoss()
    optimizer=optim.AdamW(model.parameters(),lr=0.0003,weight_decay=0.0001)
    best=0.0; history=[]; start=time.time()
    for epoch in range(args.epochs):
        model.train(); loss_sum=correct=total=0
        for x,y in train_dl:
            x,y=x.to(device),y.to(device); optimizer.zero_grad()
            out=model(x); loss=criterion(out,y); loss.backward(); optimizer.step()
            loss_sum += loss.item()*y.size(0); correct += (out.argmax(1)==y).sum().item(); total += y.size(0)
        train_loss=loss_sum/max(total,1); train_acc=correct/max(total,1)
        model.eval(); vloss=vcorrect=vtotal=0
        with torch.no_grad():
            for x,y in val_dl:
                x,y=x.to(device),y.to(device); out=model(x)
                vloss += criterion(out,y).item()*y.size(0)
                vcorrect += (out.argmax(1)==y).sum().item(); vtotal += y.size(0)
        val_loss=vloss/max(vtotal,1); val_acc=vcorrect/max(vtotal,1)
        history.append({"epoch":epoch+1,"train_loss":train_loss,"train_accuracy":train_acc,"val_loss":val_loss,"val_accuracy":val_acc})
        print(f"Epoch {epoch+1}/{args.epochs} train_acc={train_acc:.4f} val_acc={val_acc:.4f}")
        if val_acc>best:
            best=val_acc
            Path("models").mkdir(exist_ok=True)
            torch.save({"state_dict":model.state_dict(),"classes":train_ds.classes,"model_name":args.model,"img_size":size},f"models/{args.model}_best.pth")
    Path("reports/metrics").mkdir(parents=True,exist_ok=True)
    with open(f"reports/metrics/{args.model}_history.json","w") as f: json.dump({"history":history,"best_val_accuracy":best,"seconds":time.time()-start},f,indent=2)
    print("Mejor accuracy de validación:",round(best,4))
    print("Modelo guardado en models/")

if __name__=="__main__": main()