import streamlit as st
from PIL import Image
from pathlib import Path
import sys
sys.path.append("src")
from predict import predict_image

st.set_page_config(page_title="EcoClasifica Cusco",page_icon="♻️",layout="centered")
st.title("♻️ EcoClasifica Cusco")
st.write("Sistema demostrativo de clasificación de residuos mediante visión artificial.")
st.info("La predicción es una ayuda orientativa. No sustituye la separación ni las normas locales de gestión de residuos.")
model_name=st.selectbox("Modelo entrenado",["mobilenet_v2","resnet18","baseline"])
uploaded=st.file_uploader("Carga una fotografía de un residuo",type=["jpg","jpeg","png"])
if uploaded:
    image=Image.open(uploaded).convert("RGB")
    st.image(image,caption="Imagen cargada",use_container_width=True)
    if st.button("Clasificar residuo"):
        model_path=Path(f"models/{model_name}_best.pth")
        if not model_path.exists():
            st.error("Aún no existe el modelo. Primero ejecuta el entrenamiento desde la terminal.")
        else:
            label,confidence,all_probs=predict_image(image,model_name)
            st.subheader(f"Clase estimada: {label}")
            st.metric("Confianza del modelo",f"{confidence*100:.1f}%")
            st.write("Probabilidades por clase")
            st.bar_chart(all_probs)
            st.caption("Si la imagen contiene varios objetos, está borrosa o no pertenece a las clases del dataset, el resultado puede ser incorrecto.")