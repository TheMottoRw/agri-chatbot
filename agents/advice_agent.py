def generate_advice(disease, knowledge, confidence):
    return f"""
🌱 Potato Disease Analysis Report

🧪 Disease Detected: {disease}
📊 Confidence: {round(confidence * 100, 2)}%

📖 Explanation:
{knowledge}

🌾 Recommendation:
- Follow proper crop rotation
- Remove infected plants
- Ensure good drainage
- Use recommended fungicides if necessary

💡 Tip: Consult local agricultural officer if condition worsens.
"""
