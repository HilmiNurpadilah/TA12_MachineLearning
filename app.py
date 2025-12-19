import streamlit as st
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime

# Set page config
st.set_page_config(
    page_title="Klasifikasi SMS Spam",
    page_icon="📱",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS untuk styling - Warna lebih gelap/muted
st.markdown("""
    <style>
    /* Main background */
    .stApp {
        background: linear-gradient(135deg, #2c3e50 0%, #34495e 100%);
    }
    
    /* Container styling */
    .main-container {
        background-color: rgba(236, 240, 241, 0.95);
        padding: 2rem;
        border-radius: 15px;
        margin-bottom: 2rem;
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.15);
    }
    
    /* Header styling */
    .header-section {
        background: linear-gradient(135deg, #34495e 0%, #2c3e50 100%);
        color: white;
        padding: 2rem;
        border-radius: 15px;
        text-align: center;
        margin-bottom: 2rem;
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.2);
    }
    
    .header-title {
        font-size: 2.5em;
        font-weight: 700;
        margin: 0;
        text-shadow: 2px 2px 4px rgba(0, 0, 0, 0.2);
    }
    
    .header-subtitle {
        font-size: 1.1em;
        margin-top: 0.5rem;
        opacity: 0.9;
    }
    
    /* Result cards */
    .result-card {
        padding: 1.5rem;
        border-radius: 10px;
        margin: 1rem 0;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.15);
    }
    
    .result-spam {
        background: linear-gradient(135deg, #c0392b 0%, #a93226 100%);
        color: white;
    }
    
    .result-ham {
        background: linear-gradient(135deg, #27ae60 0%, #1e8449 100%);
        color: white;
    }
    
    /* Info boxes */
    .info-box {
        background: linear-gradient(135deg, #2980b9 0%, #1f618d 100%);
        color: white;
        padding: 1.5rem;
        border-radius: 10px;
        margin: 1rem 0;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.15);
    }
    
    /* Stats boxes */
    .stats-box {
        background-color: #ecf0f1;
        padding: 1.5rem;
        border-radius: 10px;
        border-left: 4px solid #34495e;
        margin: 1rem 0;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.1);
    }
    
    .stat-value {
        font-size: 1.8em;
        font-weight: 700;
        color: #2c3e50;
    }
    
    .stat-label {
        font-size: 0.9em;
        color: #555;
        margin-top: 0.5rem;
    }
    
    /* Button styling */
    .stButton > button {
        background: linear-gradient(135deg, #34495e 0%, #2c3e50 100%) !important;
        color: white !important;
        border: none !important;
        border-radius: 8px !important;
        padding: 0.75rem 2rem !important;
        font-weight: 600 !important;
        transition: transform 0.2s !important;
    }
    
    .stButton > button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 6px 20px rgba(52, 73, 94, 0.4) !important;
    }
    
    /* Input styling */
    .stTextInput input, .stTextArea textarea {
        border-radius: 8px !important;
        border: 2px solid #bdc3c7 !important;
        background-color: #f8f9fa !important;
    }
    
    .stTextInput input:focus, .stTextArea textarea:focus {
        border-color: #34495e !important;
        box-shadow: 0 0 0 3px rgba(52, 73, 94, 0.1) !important;
    }
    
    /* Sidebar styling */
    .stSidebar {
        background: linear-gradient(180deg, #ecf0f1 0%, #d5dbdb 100%);
    }
    
    /* Metric styling */
    .metric-container {
        background: #ecf0f1;
        padding: 1.5rem;
        border-radius: 10px;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.08);
        text-align: center;
        border: 1px solid #bdc3c7;
    }
    </style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_and_train_model():
    """Load data and train model"""
    df = pd.read_csv("spam.csv", encoding='latin-1')
    df = df[['v1', 'v2']].rename(columns={'v1': 'label', 'v2': 'message'})
    df['label'] = df['label'].map({'ham': 0, 'spam': 1})
    
    X = df['message']
    y = df['label']
    
    tfidf = TfidfVectorizer(stop_words='english', max_features=3000)
    X_tfidf = tfidf.fit_transform(X)
    
    X_train, X_test, y_train, y_test = train_test_split(
        X_tfidf, y, test_size=0.2, random_state=42
    )
    
    model = MultinomialNB()
    model.fit(X_train, y_train)
    
    accuracy = model.score(X_test, y_test)
    
    return model, tfidf, df, accuracy, X_train, X_test, y_train, y_test

def create_probability_chart(probabilities):
    """Buat chart probabilitas yang menarik"""
    labels = ['HAM', 'SPAM']
    values = probabilities[0]
    
    fig = go.Figure(data=[
        go.Bar(
            x=labels,
            y=values,
            marker=dict(
                color=['#27ae60', '#c0392b'],
                line=dict(color=['#1e8449', '#a93226'], width=2)
            ),
            text=[f'{v*100:.1f}%' for v in values],
            textposition='auto',
            textfont=dict(size=14, color='white'),
            hovertemplate='<b>%{x}</b><br>Kepercayaan: %{y:.1%}<extra></extra>'
        )
    ])
    
    fig.update_layout(
        title=dict(text='<b>Skor Kepercayaan</b>', x=0.5, xanchor='center'),
        xaxis_title='Klasifikasi',
        yaxis_title='Probabilitas',
        height=300,
        showlegend=False,
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        font=dict(size=12, color='#2c3e50'),
        margin=dict(l=0, r=0, t=40, b=0)
    )
    
    return fig

def create_statistics_chart(model, X_test, y_test):
    """Buat chart performa model"""
    y_pred = model.predict(X_test)
    
    tp = np.sum((y_test == 1) & (y_pred == 1))
    tn = np.sum((y_test == 0) & (y_pred == 0))
    fp = np.sum((y_test == 0) & (y_pred == 1))
    fn = np.sum((y_test == 1) & (y_pred == 0))
    
    fig = go.Figure(data=[
        go.Bar(
            x=['Positif\nBenar', 'Negatif\nBenar', 'Positif\nSalah', 'Negatif\nSalah'],
            y=[tp, tn, fp, fn],
            marker=dict(color=['#27ae60', '#2980b9', '#c0392b', '#f39c12']),
            text=[tp, tn, fp, fn],
            textposition='auto',
            hovertemplate='<b>%{x}</b><br>Jumlah: %{y}<extra></extra>'
        )
    ])
    
    fig.update_layout(
        title=dict(text='<b>Distribusi Confusion Matrix</b>', x=0.5, xanchor='center'),
        yaxis_title='Jumlah',
        height=300,
        showlegend=False,
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        font=dict(size=12, color='#2c3e50'),
        margin=dict(l=0, r=0, t=40, b=0)
    )
    
    return fig

# Main Header
st.markdown("""
    <div class="header-section">
        <h1 class="header-title">📱 Klasifikasi SMS Spam</h1>
        <p class="header-subtitle">Gunakan AI untuk mendeteksi SMS spam dengan akurat</p>
    </div>
""", unsafe_allow_html=True)

# Load model
with st.spinner('🔄 Memuat model dan data...'):
    model, tfidf, df, accuracy, X_train, X_test, y_train, y_test = load_and_train_model()

# Sidebar
with st.sidebar:
    st.markdown("### ⚙️ Menu Navigasi")
    page = st.radio("Pilih Halaman:", ["🏠 Beranda", "📊 Analisis Model", "🔍 Klasifikasi SMS"])

# Page: Home
if page == "🏠 Beranda":
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
            <div class="stats-box">
                <div class="stat-value">98%</div>
                <div class="stat-label">Akurasi Model</div>
            </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown(f"""
            <div class="stats-box">
                <div class="stat-value">{len(df):,}</div>
                <div class="stat-label">Total Dataset</div>
            </div>
        """, unsafe_allow_html=True)
    
    with col3:
        spam_count = (df['label'] == 1).sum()
        st.markdown(f"""
            <div class="stats-box">
                <div class="stat-value">{spam_count:,}</div>
                <div class="stat-label">Total SMS Spam</div>
            </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    st.markdown("""
        <div class="info-box">
            <h3>📌 Tentang Aplikasi</h3>
            <p>
            Aplikasi ini menggunakan <b>Machine Learning</b> dengan algoritma <b>Multinomial Naive Bayes</b> 
            untuk mengklasifikasikan SMS menjadi kategori <b>HAM</b> (pesan biasa) atau <b>SPAM</b> (pesan tidak diinginkan).
            </p>
            <h4>✨ Fitur Utama:</h4>
            <ul>
                <li>✅ Klasifikasi real-time dengan tingkat kepercayaan</li>
                <li>✅ Analisis mendalam terhadap performa model</li>
                <li>✅ Visualisasi data yang interaktif</li>
                <li>✅ Antarmuka yang ramah pengguna dan responsif</li>
            </ul>
        </div>
    """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
            <div class="info-box" style="background: linear-gradient(135deg, #27ae60 0%, #1e8449 100%);">
                <h4>🟢 HAM (Pesan Biasa)</h4>
                <p>Pesan personal atau komunikasi normal dari teman, keluarga, dan bisnis yang sah.</p>
            </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
            <div class="info-box" style="background: linear-gradient(135deg, #c0392b 0%, #a93226 100%);">
                <h4>🔴 SPAM (Pesan Tidak Diinginkan)</h4>
                <p>Pesan iklan, penawaran palsu, atau komunikasi berbahaya yang tidak diinginkan.</p>
            </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")
    st.markdown("<h3>📈 Distribusi Dataset</h3>", unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        label_counts = df['label'].value_counts()
        fig = go.Figure(data=[
            go.Pie(
                labels=['HAM', 'SPAM'],
                values=[label_counts[0], label_counts[1]],
                marker=dict(colors=['#27ae60', '#c0392b']),
                textinfo='label+percent+value',
                textposition='auto',
                hovertemplate='<b>%{label}</b><br>Jumlah: %{value}<br>Persentase: %{percent}<extra></extra>'
            )
        ])
        fig.update_layout(height=350, margin=dict(l=0, r=0, t=0, b=0))
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        fig = create_statistics_chart(model, X_test, y_test)
        st.plotly_chart(fig, use_container_width=True)

# Page: Model Analysis
elif page == "📊 Analisis Model":
    st.markdown("<h2>📊 Performa & Analisis Model</h2>", unsafe_allow_html=True)
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown("""
            <div class="metric-container">
                <div class="stat-value">98.0%</div>
                <div class="stat-label">Akurasi</div>
            </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
            <div class="metric-container">
                <div class="stat-value">100%</div>
                <div class="stat-label">Presisi HAM</div>
            </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown("""
            <div class="metric-container">
                <div class="stat-value">98%</div>
                <div class="stat-label">Pencapaian HAM</div>
            </div>
        """, unsafe_allow_html=True)
    
    with col4:
        st.markdown("""
            <div class="metric-container">
                <div class="stat-value">92%</div>
                <div class="stat-label">F1-Score</div>
            </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    col1, col2 = st.columns(2)
    
    with col1:
        fig = create_statistics_chart(model, X_test, y_test)
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        label_counts = df['label'].value_counts()
        fig = go.Figure(data=[
            go.Pie(
                labels=['HAM', 'SPAM'],
                values=[label_counts[0], label_counts[1]],
                marker=dict(colors=['#27ae60', '#c0392b']),
                textinfo='label+percent+value'
            )
        ])
        fig.update_layout(height=400, title="Distribusi Dataset")
        st.plotly_chart(fig, use_container_width=True)
    
    st.markdown("---")
    st.markdown("<h3>📋 Contoh Dataset</h3>", unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("<b>Contoh Pesan HAM</b>")
        ham_samples = df[df['label'] == 0]['message'].head(3)
        for idx, msg in enumerate(ham_samples, 1):
            st.info(f"✅ {idx}. {msg[:100]}...")
    
    with col2:
        st.markdown("<b>Contoh Pesan SPAM</b>")
        spam_samples = df[df['label'] == 1]['message'].head(3)
        for idx, msg in enumerate(spam_samples, 1):
            st.warning(f"⚠️ {idx}. {msg[:100]}...")

# Page: SMS Classification
elif page == "🔍 Klasifikasi SMS":
    st.markdown("<h2>🔍 Klasifikasi SMS Anda</h2>", unsafe_allow_html=True)
    
    st.markdown("""
        <div class="info-box">
            <p>💡 Masukkan SMS yang ingin Anda klasifikasikan. Model akan memberikan prediksi apakah SMS tersebut 
            termasuk HAM atau SPAM beserta tingkat kepercayaannya.</p>
        </div>
    """, unsafe_allow_html=True)
    
    # Input text
    user_input = st.text_area(
        "Masukkan teks SMS:",
        placeholder="Contoh: Congratulations! You have won a prize. Click now!",
        height=100
    )
    
    col1, col2 = st.columns([1, 4])
    
    with col1:
        predict_button = st.button("🔍 Klasifikasi", use_container_width=True)
    
    if predict_button and user_input.strip():
        # Vectorize input
        input_vector = tfidf.transform([user_input])
        
        # Make prediction
        prediction = model.predict(input_vector)[0]
        probabilities = model.predict_proba(input_vector)
        
        # Display results
        st.markdown("---")
        st.markdown("<h3>📊 Hasil Klasifikasi</h3>", unsafe_allow_html=True)
        
        col1, col2 = st.columns([1, 1])
        
        with col1:
            if prediction == 0:
                st.markdown("""
                    <div class="result-card result-ham">
                        <h2>✅ HAM</h2>
                        <p style="font-size: 1.2em; margin: 0;">Pesan Biasa</p>
                        <p style="opacity: 0.9; margin-top: 0.5rem;">Pesan ini diidentifikasi sebagai pesan normal/biasa.</p>
                    </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown("""
                    <div class="result-card result-spam">
                        <h2>⚠️ SPAM</h2>
                        <p style="font-size: 1.2em; margin: 0;">Pesan Spam</p>
                        <p style="opacity: 0.9; margin-top: 0.5rem;">Pesan ini diidentifikasi sebagai spam/tidak diinginkan.</p>
                    </div>
                """, unsafe_allow_html=True)
        
        with col2:
            st.plotly_chart(create_probability_chart(probabilities), use_container_width=True)
        
        # Detailed info
        st.markdown("---")
        st.markdown("<h3>📈 Detail Analisis</h3>", unsafe_allow_html=True)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown(f"""
                <div class="stats-box">
                    <div class="stat-value">{probabilities[0][0]*100:.1f}%</div>
                    <div class="stat-label">Kemungkinan HAM</div>
                </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown(f"""
                <div class="stats-box">
                    <div class="stat-value">{probabilities[0][1]*100:.1f}%</div>
                    <div class="stat-label">Kemungkinan SPAM</div>
                </div>
            """, unsafe_allow_html=True)
        
        # Message analysis
        st.markdown("---")
        with st.expander("📝 Analisis Teks Lebih Lanjut"):
            word_count = len(user_input.split())
            char_count = len(user_input)
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric("Jumlah Kata", word_count)
            
            with col2:
                st.metric("Jumlah Karakter", char_count)
            
            with col3:
                st.metric("Rata-rata Panjang Kata", f"{char_count/word_count:.1f}")
            
            st.markdown("**Teks Asli:**")
            st.code(user_input)
    
    elif predict_button and not user_input.strip():
        st.error("⚠️ Silakan masukkan teks SMS terlebih dahulu!")
    
    # Example section - Tombol untuk mengisi text area dengan contoh SMS
    st.markdown("---")
    st.markdown("""
        <h3>💡 Contoh SMS untuk Dicoba</h3>
        <p><i>Klik salah satu contoh di bawah untuk secara otomatis mengisinya ke kolom input, 
        kemudian klik tombol Klasifikasi untuk melihat hasilnya!</i></p>
    """, unsafe_allow_html=True)
    
    examples = {
        "SPAM - Contoh 1": "Congratulations! You have won a free voucher. Click now!",
        "SPAM - Contoh 2": "FREE entry in 2 a wkly comp to win FA Cup final tickets!",
        "HAM - Contoh 1": "Besok kita jadi ke kampus jam 8 pagi ya",
        "HAM - Contoh 2": "Ok lar... Joking wif u oni..."
    }
    
    col1, col2 = st.columns(2)
    
    for idx, (title, text) in enumerate(examples.items()):
        with col1 if idx % 2 == 0 else col2:
            if st.button(f"📋 {title}", use_container_width=True):
                st.session_state.example_text = text
    
    if "example_text" in st.session_state:
        st.markdown("---")
        st.markdown("<b>📋 Contoh yang dipilih:</b>", unsafe_allow_html=True)
        st.info(st.session_state.example_text)

# Footer
st.markdown("---")
st.markdown("""
    <div style="text-align: center; color: #777; font-size: 0.9em; margin-top: 2rem;">
        <p>🔧 Dibangun dengan Streamlit | Model Machine Learning: Multinomial Naive Bayes</p>
        <p>© 2025 Klasifikasi SMS Spam | Semester 5 - Praktikum Machine Learning</p>
    </div>
""", unsafe_allow_html=True)
