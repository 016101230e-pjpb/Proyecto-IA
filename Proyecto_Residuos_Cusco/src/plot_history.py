import json
from pathlib import Path
import matplotlib.pyplot as plt

Path("reports/figures").mkdir(parents=True,exist_ok=True)
for name in ["baseline","mobilenet_v2","resnet18"]:
    p=Path(f"reports/metrics/{name}_history.json")
    if not p.exists():
        print(f"Falta {p}; entrena primero ese modelo.")
        continue
    data=json.loads(p.read_text(encoding="utf-8"))["history"]
    epochs=[x["epoch"] for x in data]
    plt.figure(figsize=(8,5))
    plt.plot(epochs,[x["train_loss"] for x in data],label="Pérdida entrenamiento")
    plt.plot(epochs,[x["val_loss"] for x in data],label="Pérdida validación")
    plt.xlabel("Época"); plt.ylabel("Pérdida"); plt.title(f"Curvas de pérdida - {name}")
    plt.legend(); plt.grid(alpha=.25); plt.tight_layout()
    plt.savefig(f"reports/figures/{name}_loss.png",dpi=160); plt.close()
    plt.figure(figsize=(8,5))
    plt.plot(epochs,[x["train_accuracy"] for x in data],label="Accuracy entrenamiento")
    plt.plot(epochs,[x["val_accuracy"] for x in data],label="Accuracy validación")
    plt.xlabel("Época"); plt.ylabel("Accuracy"); plt.title(f"Curvas de accuracy - {name}")
    plt.legend(); plt.grid(alpha=.25); plt.tight_layout()
    plt.savefig(f"reports/figures/{name}_accuracy.png",dpi=160); plt.close()
print("Gráficos guardados en reports/figures/")