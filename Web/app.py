from flask import Flask, render_template, request, redirect
from model_bidirectional import run_bidirectional_model
from model_lstm import run_pipeline  
import model_lstm as tugas3_module
import pandas as pd

app = Flask(__name__)

@app.route('/')
def index():
    return render_template('index.html')

@app.route("/tugas1", methods=["GET", "POST"])
def tugas1():
    result = None
    if request.method == "POST":
        try:
            a = int(request.form["a"])
            b = int(request.form["b"])
            op = request.form["operator"].upper()

            if op == "AND":
                result = a and b
            elif op == "OR":
                result = a or b
            elif op == "XOR":
                result = a ^ b
            elif op == "NOT":
                result = int(not a)
        except ValueError:
            result = "Input harus berupa angka 0 atau 1."

    return render_template("tugas1.html", result=result)


@app.route('/tugas2', methods=['GET', 'POST'])
def tugas2():
    result = ""
    if request.method == 'POST':
        input_text = request.form["input_text"]
        result = run_bidirectional_model(input_text)
    return render_template('tugas2_bidirectional.html', result=result)

@app.route('/tugas3', methods=['GET','POST'])
def tugas3():
    status = None
    table_html = None
    prediction = None

    default_start = '2023-01-01'
    default_end = '2025-01-01'
    default_ticker = '^GSPC'
    default_extras = 'GOLD,RATE,NASDAQ'

    if request.method == 'POST':
        start = request.form['start_date']
        end = request.form['end_date']
        ticker = request.form['target']
        extras = request.form['extras'].split(",") if request.form['extras'] else None

        # Jalankan LSTM pipeline
        df, preds, msg = run_pipeline(start, end, main_ticker=ticker, extras=extras, seq_len=30, epochs=8, n_steps=10)
        prediction = preds
 # langsung list 10 prediksi


        if not df.empty:
            table_html = df.tail().to_html(classes='table table-dark')

        default_start = start
        default_end = end
        default_ticker = ticker
        default_extras = request.form.get('extras', '')

    return render_template('tugas3_lstm.html',
                           status=status,
                           table_html=table_html,
                           prediction=prediction,
                           default_start=default_start,
                           default_end=default_end,
                           default_ticker=default_ticker,
                           default_extras=default_extras)


@app.route('/upload_csv', methods=['POST'])
def upload_csv():
    try:
        file = request.files['csv_file']
        if not file:
            return "Tidak ada file yang diupload", 400

        df_csv = pd.read_csv(file)
        # Contoh: asumsikan kolomnya bernama 'Date' dan 'Close'
        if 'Close' not in df_csv.columns:
            return "File CSV tidak memiliki kolom 'Close'.", 400

        # Gunakan fungsi prediksi model untuk buat perbandingan (dummy example)
        df_csv['Prediksi'] = df_csv['Close'].shift(1)  # contoh dummy, nanti ganti prediksi model kamu

        html_table = df_csv.tail(10).to_html(classes="data", index=False)

        return render_template(
            'tugas3_lstm.html',
            status="Berhasil memuat file CSV dan menampilkan data perbandingan.",
            table_html=html_table,
            prediction=None,
            default_start="",
            default_end="",
            default_ticker="",
            default_extras=""
        )
    except Exception as e:
        return f"Terjadi kesalahan saat memproses file CSV: {e}", 500

if __name__ == '__main__':
    app.run(debug=True)
