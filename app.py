import streamlit as st
import tensorflow as tf
from PIL import Image
import numpy as np

# --- Page Config & Styling ---
st.set_page_config(page_title="FruitAI Expert", page_icon="🍎", layout="centered")

# Custom CSS for a beautiful chatbot look
st.markdown("""
    <style>
    .main {
        background-color: #f5f7f9;
    }
    .stChatMessage {
        border-radius: 15px;
        padding: 10px;
        margin-bottom: 10px;
    }
    /* Simple styling for the chat bubbles */
    [data-testid="stChatMessage"] {
        background-color: #ffffff;
        border: 1px solid #e0e0e0;
        box-shadow: 2px 2px 5px rgba(0,0,0,0.05);
    }
    h1 {
        color: #2e7d32;
        font-family: 'Helvetica Neue', sans-serif;
        text-align: center;
    }
    /* Sidebar styling */
    section[data-testid="stSidebar"] {
        background-color: #e8f5e9;
    }
    </style>
    """, unsafe_allow_html=True)

# --- Load Model & Labels ---
@st.cache_resource
def load_my_model():
    # Ensure this path is correct based on your folder structure
    return tf.keras.models.load_model('models/fruit_model.h5')

try:
    model = load_my_model()
except Exception as e:
    st.error("Model not found! Please run train.py first to generate 'models/fruit_model.h5'")
    st.stop()

# Important: These must match your dataset folder names in alphabetical order
labels = ['apple', 'banana', 'cherry', 'grapes', 'mango', 'orange', 'pineapple', 'strawberry', 'watermelon']

fruit_info = {
    "apple": "🍎 **Apple**: High in fiber and Vitamin C.\n\nThey come in over 7,500 varieties worldwide.\n\nThey are great for heart health and digestion.\n\nAn apple a day keeps the doctor away!",
    "banana": "🍌 **Banana**: A great source of potassium and energy.\n\nThey are actually classified as berries by botanists.\n\nThey grow on giant herbs, not woody trees.\n\nThey are the perfect pre-workout natural snack.",
    "orange": "🍊 **Orange**: Famous for high Vitamin C content.\n\nThey are a hybrid between pomelo and mandarin.\n\nOrange peel can be used to make essential oils.\n\nThey help boost your immune system significantly.",
    "strawberry": "🍓 **Strawberry**: The only fruit with seeds on the outside.\n\nThey are members of the rose family.\n\nPacked with vitamins, fiber, and antioxidants.\n\nA single strawberry has about 200 tiny seeds.",
    "mango": "🥭 **Mango**: Known as the 'King of Fruits'.\n\nThey are rich in Vitamin A and Vitamin C.\n\nThere are hundreds of types, each with a unique taste.\n\nThey originated in South Asia thousands of years ago.",
    "grapes": "🍇 **Grapes**: Grow in clusters and come in many colors.\n\nThey are used to make raisins, jelly, and juice.\n\nThey contain powerful antioxidants like resveratrol.\n\nThey have been cultivated for over 8,000 years.",
    "pineapple": "🍍 **Pineapple**: Can take up to two years to fully grow.\n\nContains bromelain, an enzyme that aids digestion.\n\nA single pineapple is actually a cluster of many berries.\n\nThey are a symbol of hospitality in many cultures.",
    "watermelon": "🍉 **Watermelon**: 92% water, making them very hydrating.\n\nEvery part, including the rind, is edible.\n\nThey are both a fruit and a vegetable.\n\nThey contain more lycopene than raw tomatoes.",
    "cherry": "🍒 **Cherry**: Belong to the rose family along with plums.\n\nA typical tree can produce 7,000 cherries.\n\nThey are known to help improve sleep quality.\n\nThey are packed with anti-inflammatory compounds."
}

# --- UI Header ---
st.title("🤖 FruitAI Chatbot")
st.write("Upload an image and I will tell you everything about it!")
st.markdown("---")

# --- Chat Logic ---
if "messages" not in st.session_state:
    st.session_state.messages = [{"role": "assistant", "content": "Hello! I am your Fruit AI. Please upload a fruit photo in the sidebar to start! ✨"}]

# Display chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# --- Sidebar for Uploads ---
with st.sidebar:
    st.header("📤 Upload Center")
    uploaded_file = st.file_uploader("Choose a fruit image...", type=["jpg", "png", "jpeg"])
    st.info(f"I can recognize: {', '.join([f.capitalize() for f in labels])}")
    
    if st.button("Clear Chat History"):
        st.session_state.messages = [{"role": "assistant", "content": "Chat cleared! How can I help you now?"}]
        st.rerun()

# --- Prediction Logic ---
if uploaded_file:
    # Open image
    img = Image.open(uploaded_file)
    
    # Process Image for Model
    img_resized = img.resize((224, 224))
    img_array = np.array(img_resized) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    
    # Check if this image was already processed to avoid repeat predictions
    last_msg = st.session_state.messages[-1]["content"] if st.session_state.messages else ""
    
    # Predict
    with st.spinner('Analyzing the fruit...'):
        prediction = model.predict(img_array)
        conf = np.max(prediction)
        
        if conf > 0.3:  # Adjusted confidence threshold
            result = labels[np.argmax(prediction)]
            response = fruit_info.get(result, "I recognized the fruit but don't have details for it.")
        else:
            response = "Hmm, I'm not very confident about this one. Please try a clearer picture of a fruit from my list!"

    # Show User Input (Image) and Bot Response
    with st.chat_message("user"):
        st.image(img, width=200, caption="Your Uploaded Fruit")
    
    with st.chat_message("assistant"):
        st.markdown(response)
    
    # Save to history
    st.session_state.messages.append({"role": "user", "content": f"Uploaded an image of a {result if conf > 0.3 else 'unknown'}"})
    st.session_state.messages.append({"role": "assistant", "content": response})