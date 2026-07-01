def get_knowledge(disease):
    knowledge_base = {
        "Early Blight": "Caused by fungus. Remove infected leaves and use fungicide like mancozeb.",
        "Late Blight": "Highly destructive fungal disease. Use resistant varieties and spray copper-based fungicide.",
        "Healthy": "No disease detected. Continue normal farming practices."
    }

    return knowledge_base.get(disease, "No data available.")