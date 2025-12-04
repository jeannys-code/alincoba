# Load CSS global
with open("style.css") as f:
    st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

# pages/4_Roles_And_Description.py
import streamlit as st

st.title("📄 Roles & App Description — Group 10")

st.header("Peran Anggota")
st.subheader("Jeanny Sherenita")
st.write("- Frontend Streamlit, dokumentasi, integrasi dan testing UI")

st.subheader("Lasmaida Harianja")
st.write("- Implementasi transformasi matriks dan pengujian matematis")

st.subheader("Mutia Anggraini")
st.write("- Implementasi konvolusi manual, background removal & optimasi")

st.write("---")
st.header("Cara Kerja Aplikasi (Singkat)")
st.write("""
1. **Transformasi Geometris**: 
   - Setiap transformasi dibangun sebagai matriks 3x3 (homogeneous coordinates).
   - Untuk setiap piksel pada gambar hasil (output), kita menggunakan invers matriks transformasi
     untuk menemukan posisi sumber (inverse mapping).
   - Nilai piksel diestimasi dengan **interpolasi bilinear** dari koordinat sumber.
2. **Konvolusi**:
   - Kernel (mis. blur 3x3, sharpen 3x3) di-flip dan digeser di seluruh citra.
   - Konvolusi diterapkan per-channel (R,G,B) dengan padding 'edge'.
3. **Background Removal**:
   - Opsi HSV threshold: masking berdasarkan rentang warna pada ruang HSV.
   - Opsi GrabCut: Algoritma segmentasi interaktif (di sini diinisialisasi dengan rectangle).
""")
