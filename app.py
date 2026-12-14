
import streamlit as st
from PIL import Image
from io import BytesIO
from huggingface_hub import InferenceClient
import base64
import json
import re

st.set_page_config(
    page_title="FoodLens AI",
    page_icon="🍱",
    layout="centered"
)

st.markdown("""
<style>
.stApp {
    background: #101820;
    color: white;
}
h1 {
    color: #72F5AC !important;
}
</style>
""", unsafe_allow_html=True)

st.title("🍱 FoodLens AI")
st.write("AI-Powered Indian Food Nutrition Scanner")

st.divider()

st.header("Scan Your Food")

st.write(
    "Upload a photo of your meal "
    "to estimate its nutritional values."
)

def analyze_food(image, portion):

    token = st.secrets["HF_TOKEN"]

    client = InferenceClient(
        provider="auto",
        api_key=token
    )

    image.thumbnail((1024, 1024))

    buffer = BytesIO()
    image.save(buffer, format="JPEG")

    image_data = base64.b64encode(
        buffer.getvalue()
    ).decode("utf-8")

    prompt = f"""
    Analyze this Indian food photograph.

    Portion guidance: {portion}

    Return only valid JSON:

    {{
      "food_name": "Food name",
      "total_calories_min": 200,
      "total_calories_max": 300,
      "protein_g": 10,
      "carbs_g": 30,
      "fat_g": 8,
      "confidence": "Low",
      "notes": "Explain uncertainty"
    }}

    Use estimates, not exact measurements.
    If food cannot be identified, say so.
    """

    response = client.chat_completion(
        model="Qwen/Qwen3-VL-8B-Instruct",
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": prompt
                    },
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": (
                                "data:image/jpeg;base64,"
                                + image_data
                            )
                        }
                    }
                ]
            }
        ],
        max_tokens=400
    )

    answer = response.choices[0].message.content

    match = re.search(r"\{.*\}", answer, re.S)

    if not match:
        raise ValueError("Invalid AI response")

    return json.loads(match.group(0))


uploaded_file = st.file_uploader(
    "Upload food photo",
    type=["jpg", "jpeg", "png"]
)

portion = st.selectbox(
    "Select portion size",
    [
        "Not sure",
        "Small",
        "Medium",
        "Large"
    ]
)

if uploaded_file:

    image = Image.open(uploaded_file).convert("RGB")

    st.image(
        image,
        caption="Your food",
        use_container_width=True
    )

    if st.button("Analyze My Food"):

        try:
            with st.spinner("AI analyzing your food..."):

                result = analyze_food(
                    image.copy(),
                    portion
                )

            st.session_state["result"] = result

        except Exception:
            st.error(
                "Analysis failed. Check API configuration "
                "and model availability."
            )

if "result" in st.session_state:

    result = st.session_state["result"]

    st.divider()
    st.header("Nutrition Report")

    st.subheader(result.get("food_name", "Food"))

    st.metric(
        "Estimated Calories",
        f'{result["total_calories_min"]}–'
        f'{result["total_calories_max"]} kcal'
    )

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Protein",
        f'{result.get("protein_g", "N/A")} g'
    )

    c2.metric(
        "Carbs",
        f'{result.get("carbs_g", "N/A")} g'
    )

    c3.metric(
        "Fat",
        f'{result.get("fat_g", "N/A")} g'
    )

    st.info(
        "Confidence: "
        + str(result.get("confidence", "Unknown"))
    )

    st.write(result.get("notes", ""))

    st.warning(
        "All nutrition values are AI estimates, "
        "not exact measurements."
    )

st.divider()

st.caption("FoodLens AI | Built for Indian Food Intelligence")
