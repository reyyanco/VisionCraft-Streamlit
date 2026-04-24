import streamlit as st
import cv2
import numpy as np
from PIL import Image

st.set_page_config(page_title="VisionCraft AI", layout="centered")

st.title("VisionCraft: Görüntü İşleme Portalı")
st.write("Yapay zeka ve geleneksel görüntü işleme yöntemlerini keşfedin.")

#Dosya yükleme alanı
uploaded_file = st.file_uploader("Bir resim seçin..", type=["jpg","jpeg","png"])

if uploaded_file is not None:
    image= Image.open(uploaded_file)
    image_array= np.array(image)

    col1,col2 = st.columns(2)

    with col1:
        st.header("Orijinal")
        st.image(image, use_container_width=True)

    st.sidebar.header("Filtre Ayarları")
    filter_option = st.sidebar.selectbox("Bir filtre seçin",
                                         ("Orijinal","Siyah-Beyaz","Sketch(karakalem)","Canny Kenar Tespiti","Gaussian Blur"))

    #Görüntü İşleme Fonksiyonları
    def process_image(img,mode):
        if mode == "Siyah-Beyaz":
            return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        elif mode== "Sketch(karakalem)":
            gray_img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
            inverted_img = 255 - gray_img
            blurred= cv2.GaussianBlur(inverted_img,(21,21),0)
            return cv2.divide(gray_img, 255-blurred,scale=256)
        elif mode== "Canny Kenar Tespiti":
            return cv2.Canny(img, 100,200)
        elif mode== "Gaussian Blur":
            return cv2.GaussianBlur(img,(15,15),0)
        return img
    processed_img= process_image(image_array,filter_option)

    with col2:
        st.header("Sonuç")
        st.image(processed_img,use_container_width=True)


    st.download_button("Sonucu İndir", data=uploaded_file,file_name="vision_craft_output.png")
        