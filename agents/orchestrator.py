from agents.disease_agent import predict_disease
from agents.knowledge_agent import get_knowledge
from agents.advice_agent import generate_advice

def run_agent(image_array):
    # Step 1: Disease detection
    result = predict_disease(image_array)

    disease = result["disease"]
    confidence = result["confidence"]

    # Step 2: Get knowledge
    knowledge = get_knowledge(disease)

    # Step 3: Generate final advice
    final_response = generate_advice(disease, knowledge, confidence)

    return {
        "disease": disease,
        "confidence": confidence,
        "advice": final_response
    }