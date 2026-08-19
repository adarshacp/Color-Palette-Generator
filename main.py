from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import cv2
import numpy as np
from sklearn.cluster import KMeans

app = Flask(__name__)
CORS(app)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/palette', methods=['POST'])
def get_palette():
    if 'file' not in request.files:
        return jsonify({"error": "No file uploaded"}), 400
    
    file = request.files['file']
    img = cv2.imdecode(np.frombuffer(file.read(), np.uint8), cv2.IMREAD_COLOR)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # Reshape and cluster colors
    pixels = img.reshape(-1, 3)
    kmeans = KMeans(n_clusters=5)
    kmeans.fit(pixels)
    colors = kmeans.cluster_centers_.astype(int)
    
    return jsonify({"colors": colors.tolist()})

if __name__ == '__main__':
    app.run(debug=True)