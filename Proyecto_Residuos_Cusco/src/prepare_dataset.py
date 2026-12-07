from pathlib import Path
import random, shutil, csv
from sklearn.model_selection import train_test_split

SEED = 42
RAW = Path("dataset/raw/RealWaste")
OUT = Path("dataset/processed")
EXT = {".jpg", ".jpeg", ".png", ".bmp"}

def main():
    if not RAW.exists():
        raise SystemExit("No se encuentra dataset/raw/RealWaste. Descargue RealWaste desde UCI y coloque allí las carpetas por clase.")
    random.seed(SEED)
    files = [(p, p.parent.name) for p in RAW.rglob("*") if p.suffix.lower() in EXT]
    if len(files) < 1000:
        raise SystemExit(f"Solo se encontraron {len(files)} imágenes. Revise la descarga del dataset.")
    labels = [y for _, y in files]
    train, temp = train_test_split(files, test_size=0.30, random_state=SEED, stratify=labels)
    temp_labels = [y for _, y in temp]
    val, test = train_test_split(temp, test_size=0.50, random_state=SEED, stratify=temp_labels)
    for split, items in [("train",train),("val",val),("test",test)]:
        for src, label in items:
            dest = OUT / split / label / src.name
            dest.parent.mkdir(parents=True, exist_ok=True)
            if not dest.exists():
                shutil.copy2(src, dest)
    with open("data/split_summary.csv","w",newline="",encoding="utf-8") as f:
        w=csv.writer(f); w.writerow(["particion","imagenes"])
        for split, items in [("train",train),("val",val),("test",test)]:
            w.writerow([split,len(items)])
    print(f"Total: {len(files)} | train: {len(train)} | val: {len(val)} | test: {len(test)}")
    print("Separación estratificada completada. No mezcle imágenes del test con entrenamiento.")

if __name__ == "__main__":
    main()