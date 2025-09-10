import os
from flask import Flask, request, jsonify
from flask_cors import CORS
from werkzeug.utils import secure_filename

# Import our RAG functions
from rag_pipeline import create_vector_store, create_qa_chain

# --- Initialization ---
import nest_asyncio
nest_asyncio.apply()

app = Flask(__name__)
CORS(app)

# --- Configuration ---
UPLOAD_FOLDER = 'rag_files'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
ALLOWED_EXTENSIONS = {'pdf'}

# --- Global variable for the QA Chain ---
# We initialize this once to avoid reloading the model on every request
qa_chain = None

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

# --- API Endpoints ---

@app.route('/upload', methods=['POST'])
def upload_file():
    if 'file' not in request.files:
        return jsonify({"error": "No file part in the request"}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({"error": "No file selected"}), 400

    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        # --- RAG Pipeline Step 1: Create and store vectors ---
        print("File uploaded. Triggering vector store creation...")
        create_vector_store()
        
        # --- Reload the QA chain with the new data ---
        global qa_chain
        qa_chain = create_qa_chain()
        
        return jsonify({"message": f"File '{filename}' uploaded and processed successfully"}), 200
    else:
        return jsonify({"error": "Invalid file type. Only PDF files are allowed."}), 400

@app.route('/ask', methods=['POST'])
def ask_question():
    data = request.get_json()
    if not data or 'query' not in data:
        return jsonify({"error": "Missing 'query' in request body"}), 400

    query = data['query']
    
    # Check if the QA chain is initialized
    if qa_chain is None:
        return jsonify({"error": "QA system not initialized. Please upload a document first."}), 503

    try:
        # --- RAG Pipeline Step 2: Use the chain to get an answer ---
        print(f"Received query: {query}")
        result = qa_chain.invoke({"query": query})
        
        # The result is a dictionary, we are interested in the 'result' key
        answer = result.get("result", "Sorry, I could not find an answer.")
        
        return jsonify({"answer": answer}), 200
    except Exception as e:
        print(f"An error occurred: {e}")
        return jsonify({"error": "An error occurred while processing your question."}), 500

# --- Main execution block ---
if __name__ == '__main__':
    # On startup, try to initialize the QA chain if a vector store already exists
    print("Flask server starting up...")
    qa_chain = create_qa_chain()
    
    app.run(debug=True, port=5000)