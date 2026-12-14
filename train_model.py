import pandas as pd
import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# 1. Baca dataset & rapikan spasi nama kolom
df = pd.read_csv('data_bersih_jatim.csv')
df.columns = df.columns.str.strip()

# 2. Filter khusus Provinsi Jawa Timur (Kode Prov == 35 -> 114 baris)
if 'Kode Prov' in df.columns:
    df = df[df['Kode Prov'] == 35].copy()

# 3. Hapus kolom identitas yang tidak digunakan (sesuai BAB IV)
kolom_buang = ['Nomor', 'Kode Prov', 'Nama Provinsi', 'Kode Kab/Kota']
df = df.drop(columns=[c for c in kolom_buang if c in df.columns])

# 4. Buat kolom target numerik Status_Kode
mapping_status = {'Agak Tahan': 1, 'Tahan': 2, 'Sangat Tahan': 3}
df['Status_Kode'] = df['Status Kerentanan'].str.strip().map(mapping_status)

# Simpan ulang data_bersih_jatim.csv yang sudah benar-benar bersih (114 baris)
df.to_csv('data_bersih_jatim.csv', index=False)

# 5. Split data latih (2024-2025) & standardisasi fitur
fitur_final = ['Indeks Ketersediaan', 'Indeks Keterjangkauan', 'Indeks Pemanfaatan']
train = df[df['Tahun'] <= 2025]
X_train, y_train = train[fitur_final], train['Status_Kode']

sc = StandardScaler().fit(X_train)
X_train_s = sc.transform(X_train)

# 6. Latih & simpan model SVM (RBF) beserta scaler
model = SVC(kernel='rbf', class_weight='balanced', random_state=42)
model.fit(X_train_s, y_train)

joblib.dump(model, 'model_ketahanan_pangan.pkl')
joblib.dump(sc, 'scaler.pkl')
print(f"Selesai! Data Jatim: {len(df)} baris. Model dan scaler berhasil disimpan!")