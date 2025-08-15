# # 
# from fastapi import FastAPI
# from pydantic import BaseModel
# import numpy as np
# import joblib
# import matplotlib.pyplot as plt
# import base64
# from io import BytesIO
# from fastapi.responses import StreamingResponse

# app = FastAPI()

# model = joblib.load("kmeans_model.pkl")
# X_train = joblib.load("training_data.pkl")  # The data you trained the KMeans on

# class InputData(BaseModel):
#     features: list

# def fig_to_base64():
#     buf = BytesIO()
#     plt.savefig(buf, format="png", bbox_inches="tight")
#     buf.seek(0)
#     img_str = base64.b64encode(buf.read()).decode("utf-8")
#     plt.close()
#     return img_str

# @app.post("/predict")
# def predict(data: InputData):
#     input_data = np.array(data.features).reshape(1, -1)
#     input_data = input_data.iloc[:,::-1]
#     prediction = model.predict(input_data)

#     # Plot 1: predicted point vs centers
#     plt.figure(figsize=(6, 6))
#     plt.scatter(model.cluster_centers_[:, 0], model.cluster_centers_[:, 1], c='red', s=200, marker='X')
#     plt.scatter(input_data[0, 0], input_data[0, 1], c='black', s=200, marker='*')
#     plt.title(f"Cluster Prediction: {prediction[0]}")
#     predicted_plot = fig_to_base64()

#     # Plot 2: full cluster visualization
#     plt.figure(figsize=(8, 6))
#     plt.scatter(X_train[:, 0], X_train[:, 1], c=model.labels_, cmap='rainbow', alpha=0.6)
#     plt.scatter(model.cluster_centers_[:, 0], model.cluster_centers_[:, 1], c='black', s=200, marker='o')
#     plt.xlabel("Annual Income")
#     plt.ylabel("Spending Score")
#     plt.title("Customer Groups")
#     full_plot = fig_to_base64()

#     return {
#         "prediction": int(prediction[0]),
#         "predicted_plot": predicted_plot,
#         "full_cluster_plot": full_plot
#     }


from fastapi import FastAPI
from pydantic import BaseModel
from fastapi.responses import StreamingResponse
import numpy as np
import joblib
import matplotlib.pyplot as plt
from io import BytesIO

app = FastAPI()

model = joblib.load("kmeans_model.pkl")
X_train = joblib.load("training_data.pkl")

class InputData(BaseModel):
    features: list

@app.post("/predict_image")
def predict_image(data: InputData):
    input_data = np.array(data.features).reshape(1, -1)
    prediction = model.predict(input_data)

    # Create a figure with 2 subplots (side-by-side)
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))

    # Plot 1: Predicted point vs centers
    axes[0].scatter(model.cluster_centers_[:, 0], model.cluster_centers_[:, 1], c='red', s=200, marker='X')
    axes[0].scatter(input_data[0, 0], input_data[0, 1], c='black', s=200, marker='*')
    axes[0].set_title(f"Cluster Prediction: {prediction[0]}")

    # Plot 2: Full cluster visualization
    axes[1].scatter(X_train[:, 0], X_train[:, 1], c=model.labels_, cmap='rainbow', alpha=0.6)
    axes[1].scatter(model.cluster_centers_[:, 0], model.cluster_centers_[:, 1], c='black', s=200, marker='o')
    axes[1].set_xlabel("Annual Income")
    axes[1].set_ylabel("Spending Score")
    axes[1].set_title("Customer Groups")

    # Save combined figure to buffer
    buf = BytesIO()
    plt.tight_layout()
    plt.savefig(buf, format="png", bbox_inches="tight")
    buf.seek(0)
    plt.close()

    return StreamingResponse(buf, media_type="image/png")
