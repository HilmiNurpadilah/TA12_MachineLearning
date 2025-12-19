# 📱 SMS Spam Classifier - Streamlit Application

Aplikasi web modern untuk klasifikasi SMS menggunakan Machine Learning dengan algoritma Multinomial Naive Bayes.

## ✨ Fitur Utama

- 🎯 **Klasifikasi Real-time**: Prediksi SMS secara instan dengan confidence score
- 📊 **Visualisasi Interaktif**: Dashboard dengan grafik Plotly yang menarik
- 📈 **Analisis Mendalam**: Statistik performa model dan analisis dataset
- 🎨 **UI/UX Modern**: Interface yang estetik dengan gradient colors dan animasi smooth
- ⚡ **Performance**: Model terlatih dengan akurasi 98%
- 📱 **Responsive Design**: Bekerja sempurna di desktop, tablet, dan mobile

## 🛠️ Instalasi

### 1. Clone/Extract Project
```bash
cd "c:\Users\hilmi\Documents\SEMESTER 5\Prak machine learning\Prak 13\TA-12"
```

### 2. Buat Virtual Environment (Opsional tapi Recommended)
```bash
python -m venv venv
venv\Scripts\activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

## 🚀 Menjalankan Aplikasi

### Cara 1: Menggunakan Streamlit (RECOMMENDED)
```bash
streamlit run app.py
```

Aplikasi akan otomatis membuka di browser pada `http://localhost:8501`

### Cara 2: Menggunakan PowerShell
```powershell
python -m streamlit run app.py
```

## 📄 File-file Penting

```
TA-12/
├── app.py                 # 🎨 Aplikasi Streamlit (Main File)
├── Klasifikasi-SMS.ipynb  # 📓 Jupyter Notebook dengan model training
├── spam.csv               # 📊 Dataset SMS
├── requirements.txt       # 📦 Dependencies
└── README.md             # 📖 Dokumentasi (file ini)
```

## 🎯 Cara Menggunakan Aplikasi

### 1. **Halaman Home** 🏠
   - Lihat statistik ringkas model
   - Pelajari tentang klasifikasi HAM dan SPAM
   - Lihat distribusi dataset

### 2. **Analisis Model** 📊
   - Performa lengkap model (Accuracy, Precision, Recall, F1-Score)
   - Confusion Matrix dan distribusi data
   - Sample pesan HAM dan SPAM

### 3. **Klasifikasi SMS** 🔍
   - Masukkan teks SMS yang ingin diklasifikasikan
   - Lihat hasil prediksi dengan confidence score
   - Gunakan contoh SMS yang disediakan
   - Analisis detail teks (jumlah kata, karakter, dll)

## 📊 Dataset

Dataset terdiri dari **5,572 pesan SMS** dengan komposisi:
- **87%** HAM (Pesan Biasa) = 4,827 pesan
- **13%** SPAM (Pesan Tidak Diinginkan) = 747 pesan

## 🤖 Model Machine Learning

**Algoritma**: Multinomial Naive Bayes
**Feature Extraction**: TF-IDF Vectorizer
**Akurasi**: 98.03%
**Test Set Size**: 20%

### Performa Model:
```
Accuracy: 0.9803 (98.03%)
Precision (HAM): 0.98
Recall (HAM): 1.00
F1-Score (HAM): 0.99
Precision (SPAM): 1.00
Recall (SPAM): 0.85
F1-Score (SPAM): 0.92
```

## 🎨 Fitur Design

### Custom Styling
- Gradient background (Purple to Pink)
- Rounded cards dengan shadow effects
- Color-coded results (Green untuk HAM, Red untuk SPAM)
- Smooth animations dan hover effects
- Responsive layout dengan Streamlit columns

### Interactive Charts
- Pie charts untuk distribusi data
- Bar charts untuk confusion matrix
- Confidence score visualization
- Hover tooltips untuk detail

## 💡 Tips Penggunaan

1. **Untuk SMS Panjang**: Model bekerja lebih akurat untuk SMS dengan panjang standar (20-50 kata)
2. **Bahasa**: Model terlatih dengan SMS Inggris, tapi juga bisa mendeteksi SMS bahasa lain
3. **Special Characters**: SMS dengan URL atau special characters sering diindikasikan sebagai SPAM
4. **Percaya Confidence Score**: Jika confidence lebih dari 80%, hasil prediksi sangat reliable

## 🔧 Troubleshooting

### Error: "No module named 'streamlit'"
```bash
pip install streamlit
```

### Error: "No such file or directory: 'spam.csv'"
- Pastikan file `spam.csv` ada di folder yang sama dengan `app.py`

### Port sudah digunakan
```bash
streamlit run app.py --server.port 8502
```

### Aplikasi lambat
- Refresh browser (Ctrl+F5)
- Restart terminal dan jalankan ulang
- Check koneksi internet untuk Plotly CDN

## 📚 Referensi

- [Streamlit Documentation](https://docs.streamlit.io)
- [Scikit-learn Naive Bayes](https://scikit-learn.org/stable/modules/naive_bayes.html)
- [Plotly Python](https://plotly.com/python/)
- [TF-IDF Vectorizer](https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html)

## 📞 Support

Jika ada error atau pertanyaan:
1. Cek dokumentasi Streamlit
2. Pastikan semua dependencies terinstall dengan `pip list`
3. Cek file `spam.csv` tersedia
4. Restart aplikasi

## 📝 License

Proyek ini dibuat untuk keperluan pembelajaran Semester 5 - Praktikum Machine Learning

---

**Dibuat dengan ❤️ menggunakan Streamlit, Scikit-learn, dan Plotly**
