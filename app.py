from flask import Flask, render_template, request
import joblib

app = Flask(__name__)
model = joblib.load('model_ketahanan_pangan.pkl')
scaler = joblib.load('scaler.pkl')
label_map = {1: 'Agak Tahan', 2: 'Tahan', 3: 'Sangat Tahan'}

@app.route('/', methods=['GET', 'POST'])
def index():
    hasil = None
    aspek_lemah = None
    if request.method == 'POST':
        ketersediaan = float(request.form['ketersediaan'])
        keterjangkauan = float(request.form['keterjangkauan'])
        pemanfaatan = float(request.form['pemanfaatan'])

        X = scaler.transform([[ketersediaan, keterjangkauan, pemanfaatan]])
        pred = model.predict(X)[0]
        hasil = label_map[pred]

        nilai = {'Ketersediaan': ketersediaan, 'Keterjangkauan': keterjangkauan, 'Pemanfaatan': pemanfaatan}
        aspek_lemah = min(nilai, key=nilai.get)

    return render_template('index.html', hasil=hasil, aspek_lemah=aspek_lemah)

if __name__ == '__main__':
    app.run(debug=True)