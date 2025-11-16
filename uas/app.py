from flask import Flask, request, jsonify
import joblib
import random
from flask_cors import CORS

app = Flask(__name__)
CORS(app)  # WAJIB agar HTML bisa fetch dari browser

# Load model
model = joblib.load("model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

responses = {
    "ucapan": ["Halo! Ada yang bisa dibantu? 😊", "Selamat datang di Klinik Sehat! Ada yang bisa saya bantu?"],
    "jam_buka": ["Klinik buka 08.00–17.00 WIB, Senin–Sabtu."],
    "lokasi": ["Klinik Sehat berlokasi di Jl. Kesehatan No. 123, Jakarta Pusat"],
    "layanan": ["Kami menyediakan layanan: \n1. Konsultasi Umum\n2. Pemeriksaan Gigi\n3. Laboratorium\n4. Farmasi"],
    "biaya": ["Biaya konsultasi umum Rp 100.000, konsultasi spesialis mulai Rp 200.000"],
    "dokter": ["Kami memiliki dokter umum dan spesialis yang berpengalaman. Silakan datang langsung untuk informasi jadwal praktik."],
    "pendaftaran": ["Untuk pendaftaran:\n1. Datang langsung ke klinik\n2. Hubungi (021) 555-1234\n3. WhatsApp di 0812-3456-7890"],
    "kontak": ["Hubungi kami:\nTelp: (021) 555-1234\nWA: 0812-3456-7890\nEmail: info@kliniksehat.com"],
    "default": ["Maaf, saya belum mengerti. Bisa diulangi dengan cara lain?", "Mohon maaf, coba tanyakan dengan kata-kata yang berbeda."]
}

@app.route("/chat", methods=["POST", "GET"])
def chat():
    if request.method == "OPTIONS":
        # Untuk CORS preflight
        return jsonify({"status": "OK"}), 200

    data = request.get_json()
    user_input = data.get("message", "")

    if not user_input:
        return jsonify({"reply": "Tolong tuliskan pesan."})

    vec = vectorizer.transform([user_input])
    label = model.predict(vec)[0]
    reply = random.choice(responses.get(label, ["Maaf, saya belum mengerti."]))

    return jsonify({"reply": reply})


if __name__ == "__main__":
    print("✅ Server aktif di: http://localhost:5000/chat")
    app.run(debug=True, port=5000)
